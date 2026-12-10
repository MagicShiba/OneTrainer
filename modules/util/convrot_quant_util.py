"""Dequantization for ComfyUI pre-quantized checkpoints (convrot int8 and plain int8).

The Ideogram 4.6 single-file releases come in two shapes: a bf16 file with no
quantization markers, and an int8 file whose linears carry ComfyUI's
``<prefix>.comfy_quant`` marker (a uint8 tensor holding a JSON config) next to
``<prefix>.weight`` (int8 codes) and ``<prefix>.weight_scale``. Decoding that
needs the ConvRot rotation, which is not a ComfyUI quant format OneTrainer has
otherwise (its quantization works on live modules, not on checkpoints).

ConvRot (arXiv:2512.03673) rotates the weight rows with a block *regular*
Hadamard transform before the per-row symmetric int8 quantization. The rotation
is symmetric and orthonormal, so dequantizing is "scale up, then rotate again".
Without undoing it the weights are numerically meaningless, which is why the
int8 files cannot just be fed into ``load_state_dict``.

Only the formats this code path actually meets are decoded -- ``int8_tensorwise``
with or without the ``convrot`` flag. Everything else raises with a message
naming the prefix and format, so an unexpected release fails loudly instead of
producing a silently garbled model.
"""

import json

import torch
from torch import Tensor

from safetensors import safe_open

# a comfy checkpoint marks each quantized submodule with this suffix
COMFY_QUANT_MARKER = ".comfy_quant"

# uint8 JSON blobs comfy repacks sometimes carry as attention hints; not weights
NON_WEIGHT_SUFFIXES = (".comfy_attention.config",)

_hadamard_cache: dict[tuple[int, str, torch.dtype], Tensor] = {}


def largest_pow4_divisor(dim: int) -> int:
    """Largest power-of-4 divisor of ``dim`` (1 when it is odd)."""
    block = 1
    while dim % (block * 4) == 0:
        block *= 4
    return block


def regular_hadamard(rot_size: int, device: torch.device, dtype: torch.dtype = torch.float32) -> Tensor:
    """The ConvRot rotation matrix: Kronecker powers of the 4x4 regular Hadamard.

    Regular (not the standard all-ones-row Hadamard) so every row sums to the
    same value, which is what spreads row and column outliers symmetrically.
    """
    key = (rot_size, str(device), dtype)
    cached = _hadamard_cache.get(key)
    if cached is not None:
        return cached

    r4 = torch.tensor(
        [[1.0, 1.0, 1.0, -1.0], [1.0, 1.0, -1.0, 1.0], [1.0, -1.0, 1.0, 1.0], [-1.0, 1.0, 1.0, 1.0]],
        dtype=torch.float32,
        device="cpu",
    )
    h = r4
    while h.shape[0] < rot_size:
        h = torch.kron(h, r4)
    if h.shape[0] != rot_size:
        raise ValueError(f"convrot block size {rot_size} is not a power of 4")

    # fp32 keeps every entry exactly +-1 through the krons, and rot_size is a
    # power of 4 so dividing by its square root is exact
    h = (h / rot_size ** 0.5).to(device=device, dtype=dtype)
    _hadamard_cache[key] = h
    return h


def rotate_last_dim(x: Tensor, rot_size: int) -> Tensor:
    """Apply the block rotation along the last dim. Self-inverse (symmetric and
    orthonormal), so the same call both rotates and un-rotates."""
    if rot_size <= 1:
        return x
    if x.shape[-1] % rot_size != 0:
        raise ValueError(
            f"convrot block size {rot_size} does not divide the last dim {x.shape[-1]}"
        )

    shape = x.shape
    work = x.reshape(-1, shape[-1] // rot_size, rot_size).float()
    h = regular_hadamard(rot_size, x.device)
    return torch.matmul(work, h).reshape(shape).to(x.dtype)


def parse_comfy_quant_marker(blob: Tensor) -> dict:
    """The JSON config a ``.comfy_quant`` marker tensor holds."""
    return json.loads(bytes(blob.cpu().tolist()).decode("utf-8"))


def _rotation_size(config: dict, in_features: int) -> int:
    if not config.get("convrot"):
        # plain per-row int8: no rotation was applied on the way in
        return 1

    rot_size = int(config.get("convrot_groupsize", 256))
    # trust the marker, but never beyond what the row length can hold: the
    # rotation is applied per row, so an oversized block cannot have been used
    return min(rot_size, largest_pow4_divisor(in_features))


def dequantize_entry(codes: Tensor, scales: Tensor, config: dict, dtype: torch.dtype) -> Tensor:
    """One marked module: int8 codes + scales -> dequantized float weight.

    ``scales`` is per output row for the convrot storage, but a plain
    per-tensor int8 file stores a single one; both are accepted.
    """
    format_name = config.get("format")
    if format_name != "int8_tensorwise":
        raise ValueError(
            f"unsupported comfy quant format {format_name!r} "
            "(this loader decodes int8_tensorwise / convrot only)"
        )

    rows = codes.shape[0]
    scale = scales.to(torch.float32).reshape(-1)
    if scale.numel() == 1:
        weight = codes.to(torch.float32) * scale[0]
    elif scale.numel() == rows:
        weight = codes.to(torch.float32) * scale.unsqueeze(1)
    else:
        raise ValueError(
            f"weight_scale holds {scale.numel()} values for {rows} output rows"
        )

    rot_size = _rotation_size(config, codes.shape[1])
    return rotate_last_dim(weight, rot_size).to(dtype)


def _iter_markers(keys: list[str]) -> set[str]:
    """The module prefixes a checkpoint marks as quantized."""
    return {key[: -len(COMFY_QUANT_MARKER)] for key in keys if key.endswith(COMFY_QUANT_MARKER)}


def dequantize_state_dict(state_dict: dict[str, Tensor], dtype: torch.dtype) -> tuple[dict[str, Tensor], int]:
    """Dequantize an already-loaded checkpoint. Returns (state_dict, num_modules).

    Markers, scales and comfy attention blobs are dropped, so the result loads
    into a plain float module tree.
    """
    marker_prefixes = _iter_markers(list(state_dict.keys()))
    if not marker_prefixes:
        return dict(state_dict), 0

    configs = {
        prefix: parse_comfy_quant_marker(state_dict[prefix + COMFY_QUANT_MARKER])
        for prefix in marker_prefixes
    }

    out: dict[str, Tensor] = {}
    converted = 0
    for key, value in state_dict.items():
        if key.endswith(COMFY_QUANT_MARKER) or key.endswith(NON_WEIGHT_SUFFIXES):
            continue

        prefix, _, leaf = key.rpartition(".")
        if prefix in configs:
            if leaf == "weight_scale":
                continue
            if leaf == "weight":
                scale_key = prefix + ".weight_scale"
                if scale_key not in state_dict:
                    raise ValueError(f"quantized module {prefix} has no weight_scale")
                out[key] = dequantize_entry(value, state_dict[scale_key], configs[prefix], dtype)
                converted += 1
                continue
        out[key] = value

    return out, converted


def dequantize_file(
        path: str,
        dtype: torch.dtype,
        status_fn=None,
) -> tuple[dict[str, Tensor], int]:
    """Same as ``dequantize_state_dict`` but streams the file tensor by tensor.

    Reading the whole int8 file into a dict and then dequantizing would hold
    both copies at once (an extra ~half-model of RAM on a large transformer);
    this holds only the dequantized result plus the single tensor in flight.
    """
    out: dict[str, Tensor] = {}
    converted = 0
    with safe_open(path, framework="pt", device="cpu") as handle:
        keys = list(handle.keys())
        key_set = set(keys)
        marker_prefixes = _iter_markers(keys)
        configs = {
            prefix: parse_comfy_quant_marker(handle.get_tensor(prefix + COMFY_QUANT_MARKER))
            for prefix in marker_prefixes
        }

        if status_fn is not None and configs:
            status_fn(f"  - dequantizing {len(configs)} convrot/int8 modules")

        for key in keys:
            if key.endswith(COMFY_QUANT_MARKER) or key.endswith(NON_WEIGHT_SUFFIXES):
                continue

            prefix, _, leaf = key.rpartition(".")
            if prefix in configs:
                if leaf == "weight_scale":
                    continue
                if leaf == "weight":
                    scale_key = prefix + ".weight_scale"
                    if scale_key not in key_set:
                        raise ValueError(f"quantized module {prefix} has no weight_scale")
                    out[key] = dequantize_entry(
                        handle.get_tensor(key), handle.get_tensor(scale_key), configs[prefix], dtype,
                    )
                    converted += 1
                    continue
            out[key] = handle.get_tensor(key)

    return out, converted


def read_quantization_map(path: str) -> dict[str, tuple[str, dict]]:
    """``weight key`` -> ``(weight_scale key, marker config)`` for a marked file.

    Reads only the marker blobs, so it costs nothing next to the weights. Used to
    dequantize one tensor at a time while streaming, instead of materializing the
    whole file first.
    """
    out: dict[str, tuple[str, dict]] = {}
    with safe_open(path, framework="pt", device="cpu") as handle:
        keys = set(handle.keys())
        for prefix in _iter_markers(list(keys)):
            scale_key = prefix + ".weight_scale"
            if scale_key not in keys:
                raise ValueError(f"quantized module {prefix} has no weight_scale")
            out[prefix + ".weight"] = (
                scale_key, parse_comfy_quant_marker(handle.get_tensor(prefix + COMFY_QUANT_MARKER)),
            )
    return out
