"""A frozen, pre-trained adapter that lives on the diffusion model while training.

Ideogram 4.6 ships as a 12-step distilled checkpoint. Training a LoRA on the
distilled weights alone undershoots, so ai-toolkit loads a small adapter
(``ostris/ideogram_4_training_adapter``) that stays active during training and
is switched off while sampling: the finished LoRA is meant to run on the
unadapted base, not on base-plus-adapter. OneTrainer fetches it by default when
no path is given; it can be overridden with a local file or Hub reference.

The adapter is a plain LoRA in the checkpoint's native (fused qkv) layout with
alpha equal to its rank, so it merges with a scale of 1. It is never trained,
never saved into the LoRA, and never part of ``state_dict`` -- it only wraps the
forward of the layers it targets.

Because it wraps from outside the module tree, nothing moves it along with the
model: it is homed once, by ``to()``, on the train device in the run dtype
(tens of MB, not worth following layer offloading), and its forward is strictly
readonly. Both matter: the transformer blocks are compiled together with their
activation checkpoint, which forbids writes to anything outside the graph.
"""

from collections.abc import Iterator, Mapping

import torch
import torch.nn.functional as F
from torch import Tensor, nn

DEFAULT_IDEOGRAM_4_6_TRAINING_ADAPTER_REPO = "ostris/ideogram_4_training_adapter"
DEFAULT_IDEOGRAM_4_6_TRAINING_ADAPTER_FILE = "ideogram46_training_adapter_v1.safetensors"

# values that mean "train without the adapter"; everything else (including empty) is a reference
ADAPTER_DISABLED_VALUES = frozenset({"none", "off", "false", "disabled"})

# the fused qkv projection has one adapter shared by the three attention projections
_QKV_LEAVES = ("attention.to_q", "attention.to_k", "attention.to_v")


class _AdaptedLinear:
    """Adds a frozen rank-r delta to one layer by wrapping its forward."""

    def __init__(
            self,
            module: nn.Module,
            a: Tensor,
            b: Tensor,
            scale: float,
    ):
        self.module = module
        self.a = a
        self.b = b
        self.scale = scale
        self.enabled = True
        self._orig_forward = None
        # quantized layers expose a fused lora path that the LoRA module calls instead of forward, so the
        # delta has to be added there too; the two paths never run for the same call
        self._orig_forward_with_lora = None

    def apply(self):
        self._orig_forward = self.module.forward
        self.module.forward = self.forward

        if hasattr(self.module, "forward_with_lora"):
            self._orig_forward_with_lora = self.module.forward_with_lora
            self.module.forward_with_lora = self.forward_with_lora

    def to(self, device: torch.device | None = None, dtype: torch.dtype | None = None):
        """Move/cast the adapter tensors. The only place they are ever rebound.

        Deliberately outside forward: the blocks are compiled together with their activation
        checkpoint, and dynamo refuses to trace a write to a variable that lives outside the
        checkpoint's scope -- a device/dtype re-cast cached on the wrapper inside the forward is
        exactly that.
        """
        if device is not None:
            self.a = self.a.to(device=device)
            self.b = self.b.to(device=device)
        if dtype is not None:
            self.a = self.a.to(dtype=dtype)
            self.b = self.b.to(dtype=dtype)

    def remove(self):
        """Unwrap the layer, leaving it exactly as it was."""
        if self._orig_forward is not None:
            self.module.forward = self._orig_forward
            self._orig_forward = None
        if self._orig_forward_with_lora is not None:
            self.module.forward_with_lora = self._orig_forward_with_lora
            self._orig_forward_with_lora = None

    def forward(self, x: Tensor, *args, **kwargs) -> Tensor:
        return self._add_delta(self._orig_forward(x, *args, **kwargs), x)

    def forward_with_lora(self, x: Tensor, *args, **kwargs) -> Tensor:
        return self._add_delta(self._orig_forward_with_lora(x, *args, **kwargs), x)

    def _add_delta(self, out: Tensor, x: Tensor) -> Tensor:
        if not self.enabled:
            return out

        # Readonly in forward. `to()` homes the adapter on the train device in the run dtype, so this
        # branch is a no-op in the steady state; it only absorbs an unexpected device/dtype (a layer
        # running at a different precision) and casts into the graph instead of onto the wrapper.
        a, b = self.a, self.b
        if a.device != x.device or a.dtype != x.dtype:
            a = a.to(device=x.device, dtype=x.dtype)
            b = b.to(device=x.device, dtype=x.dtype)

        return out + F.linear(F.linear(x, a), b) * self.scale


class TrainingAdapter:
    def __init__(
            self,
            transformer: nn.Module,
            state_dict: Mapping[str, Tensor],
            scale: float = 1.0,
    ):
        self.scale = scale
        self._layers: list[_AdaptedLinear] = []

        for path, a, b, tensor_scale in _adapter_pairs(state_dict):
            try:
                module = transformer.get_submodule(path)
            except AttributeError as e:
                raise ValueError(
                    f"training adapter targets {path}, which the transformer does not have"
                ) from e

            _check_shape(path, module, a, b)

            layer = _AdaptedLinear(module, a, b, self.scale * tensor_scale)
            layer.apply()
            self._layers.append(layer)

        if not self._layers:
            raise ValueError("training adapter contains no lora_A/lora_B tensors")

    def targets_any(self, modules) -> bool:
        return any(layer.module is module for layer in self._layers for module in modules)

    def set_enabled(self, enabled: bool):
        for layer in self._layers:
            layer.enabled = enabled

    def to(self, device: torch.device | None = None, dtype: torch.dtype | None = None):
        """Home the adapter for the run: device and dtype of the forward it will wrap.

        The adapter is a plain wrapper object, not part of the module tree, so nothing moves it along
        with the transformer; call this once the train device and dtype are known.
        """
        for layer in self._layers:
            layer.to(device=device, dtype=dtype)

    def remove(self):
        """Unwrap every layer, leaving the transformer exactly as it was."""
        for layer in self._layers:
            layer.remove()
        self._layers = []

    def __len__(self) -> int:
        return len(self._layers)


def _check_shape(path: str, module: nn.Module, a: Tensor, b: Tensor):
    """Reject a checkpoint whose adapter does not fit the layer it names."""
    in_features = getattr(module, "in_features", None)
    out_features = getattr(module, "out_features", None)

    if in_features is not None and a.shape[1] != in_features:
        raise ValueError(
            f"training adapter for {path} expects {a.shape[1]} inputs, the layer takes {in_features}"
        )
    if out_features is not None and b.shape[0] != out_features:
        raise ValueError(
            f"training adapter for {path} produces {b.shape[0]} outputs, the layer produces {out_features}"
        )


def _adapter_pairs(state_dict: Mapping[str, Tensor]) -> Iterator[tuple[str, Tensor, Tensor, float]]:
    """Yield ``(diffusers module path, lora_A, lora_B, scale)`` per targeted layer.

    The native layout fuses q/k/v into one ``attention.qkv`` projection and calls
    the output projection ``attention.o``; diffusers splits the former and names
    the latter ``attention.to_out.0``. Everything else (feed_forward, the AdaLN
    modulation) already shares its name.
    """
    grouped: dict[str, dict[str, Tensor | float]] = {}

    for key, value in state_dict.items():
        name = key[len("diffusion_model."):] if key.startswith("diffusion_model.") else key

        if name.endswith(".lora_A.weight"):
            grouped.setdefault(name[: -len(".lora_A.weight")], {})["a"] = value
        elif name.endswith(".lora_B.weight"):
            grouped.setdefault(name[: -len(".lora_B.weight")], {})["b"] = value
        elif name.endswith(".alpha"):
            grouped.setdefault(name[: -len(".alpha")], {})["alpha"] = value
        else:
            raise ValueError(f"unexpected training adapter tensor: {key}")

    for prefix, tensors in grouped.items():
        if "a" not in tensors or "b" not in tensors:
            raise ValueError(f"training adapter module {prefix} is missing lora_A or lora_B")

        a, b = tensors["a"], tensors["b"]
        rank = a.shape[0]
        tensor_scale = float(tensors["alpha"]) / rank if "alpha" in tensors else 1.0

        if prefix.endswith("attention.qkv"):
            if b.shape[0] % len(_QKV_LEAVES) != 0:
                raise ValueError(
                    f"training adapter qkv output {b.shape[0]} is not divisible by {len(_QKV_LEAVES)}"
                )
            base = prefix[: -len("attention.qkv")]
            for leaf, chunk in zip(_QKV_LEAVES, b.chunk(len(_QKV_LEAVES), dim=0), strict=True):
                yield base + leaf, a, chunk, tensor_scale
        elif prefix.endswith("attention.o"):
            yield prefix[: -len("attention.o")] + "attention.to_out.0", a, b, tensor_scale
        else:
            yield prefix, a, b, tensor_scale
