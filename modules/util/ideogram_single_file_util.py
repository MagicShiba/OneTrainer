"""Single-file (ComfyUI / original layout) Ideogram 4.x checkpoints.

A ComfyUI release of an Ideogram transformer uses the architecture's native key
layout: attention projections fused into one ``qkv`` linear and the output
projection named ``o``, everything else already matching diffusers. That is the
same layout OneTrainer writes for ``ModelFormat.ORIGINAL_TRANSFORMER``
(``IdeogramModel.checkpoint_diffusers_to_original()``), so loading is the exact
inverse of an existing save path -- which is what makes it testable without
touching a gated repository.

The transformer config is derived from the tensors instead of a config.json:
the single file ships none, and the diffusers repository's copy is gated. Every
field that matters is pinned by a tensor shape (depth by the block index set,
widths by the projection shapes); only the rope base / MRoPE split / norm eps
are not, and those keep the architecture defaults the checkpoint was trained
with -- the same assumption AI-Toolkit's loader makes.
"""

from torch import Tensor

from modules.util.convrot_quant_util import COMFY_QUANT_MARKER, NON_WEIGHT_SUFFIXES

from safetensors import safe_open


# prefixes comfy repacks put in front of the transformer keys
_TRANSFORMER_PREFIXES = ("model.diffusion_model.", "diffusion_model.", "transformer.")

# the reference-image path (Ideogram 4.6) has no module in the diffusers class;
# a text-to-image LoRA does not use it, so it is dropped rather than failing the
# strict load. Plain 4.0 checkpoints have none of these keys.
_REFERENCE_KEY_PREFIXES = ("ref_latent_proj.", "reference_latent_indicator.")

# comfy -> transformers-lib module paths for the Qwen3-VL text encoder
_TEXT_ENCODER_PREFIXES = (
    ("model.layers.", "language_model.layers."),
    ("model.embed_tokens.", "language_model.embed_tokens."),
    ("model.norm.", "language_model.norm."),
    ("model.visual.", "visual."),
)

# tensors a quantized repack carries that have no module counterpart: the marker blob, the per-row scales
# and attention hints. They never enter a key plan; the dequantization consumes them instead.
_NON_MODULE_SUFFIXES = (COMFY_QUANT_MARKER, ".weight_scale", *NON_WEIGHT_SUFFIXES)


def read_safetensors_file(path: str) -> dict[str, Tensor]:
    """Read a checkpoint into memory tensor by tensor (mmap backed, no pickle)."""
    state_dict: dict[str, Tensor] = {}
    with safe_open(path, framework="pt", device="cpu") as handle:
        for key in handle.keys():
            state_dict[key] = handle.get_tensor(key)
    return state_dict


def strip_transformer_prefix(state_dict: dict[str, Tensor]) -> dict[str, Tensor]:
    """Drop a comfy repack's top prefix, if the whole file carries one."""
    prefix = _transformer_prefix(state_dict.keys())
    if prefix is None:
        return state_dict
    return {key[len(prefix):]: value for key, value in state_dict.items()}


def is_original_layout(state_dict: dict[str, Tensor]) -> bool:
    """True for the fused-qkv native layout, False for diffusers' split q/k/v."""
    return any(key.endswith("attention.qkv.weight") for key in state_dict)


def read_checkpoint_shapes(path: str) -> dict[str, tuple[int, ...]]:
    """Key -> shape for a checkpoint, without reading a single weight.

    The safetensors header holds the shapes, so config inference and the key plan
    stay cheap even for a 16 GB file that is about to be streamed.
    """
    with safe_open(path, framework="pt", device="cpu") as handle:
        return {key: tuple(handle.get_slice(key).get_shape()) for key in handle.keys()}


def _shape_of(value) -> tuple[int, ...]:
    # config inference only needs shapes, so it accepts a tensor or a bare shape tuple
    return tuple(value.shape) if isinstance(value, Tensor) else tuple(value)


def _transformer_prefix(keys) -> str | None:
    """The comfy top prefix this file carries, if every key has one."""
    keys = list(keys)
    for prefix in _TRANSFORMER_PREFIXES:
        if keys and all(key.startswith(prefix) for key in keys):
            return prefix
    return None


def transformer_key_plan(
        shapes: dict[str, tuple[int, ...]] | dict[str, Tensor],
) -> tuple[dict[str, str], dict[str, tuple[int, int]], int]:
    """Checkpoint key -> diffusers key, as data instead of a converted dict.

    Returns ``(key_map, row_ranges, dropped_reference)``: ``key_map`` maps each
    module key to the checkpoint key it is read from, ``row_ranges`` gives the row
    slice of the fused qkv for the three split projections. The whole-file reader
    and the streaming loader both plan from this, so the two cannot drift apart.

    Two renames only: the fused ``qkv`` is split into ``to_q``/``to_k``/``to_v``
    along the output dim (q, k, v row order -- the inverse of the fusion
    OneTrainer's saver applies), and ``attention.o`` becomes
    ``attention.to_out.0``. Everything else already carries its diffusers name.
    """
    prefix = _transformer_prefix(shapes.keys())
    fused = any(key.endswith("attention.qkv.weight") for key in shapes)

    key_map: dict[str, str] = {}
    row_ranges: dict[str, tuple[int, int]] = {}
    dropped_reference = 0

    for key, value in shapes.items():
        if key.endswith(_NON_MODULE_SUFFIXES):
            continue

        module_key = key[len(prefix):] if prefix is not None else key
        if module_key.startswith(_REFERENCE_KEY_PREFIXES):
            dropped_reference += 1
            continue

        if fused and ".attention.qkv." in module_key:
            head, _, leaf = module_key.partition(".attention.qkv.")
            rows = _shape_of(value)[0]
            if rows % 3 != 0:
                raise ValueError(f"fused qkv {key} has {rows} rows, not divisible by 3")
            third = rows // 3
            for index, leaf_name in enumerate(("to_q", "to_k", "to_v")):
                target = f"{head}.attention.{leaf_name}.{leaf}"
                key_map[target] = key
                row_ranges[target] = (index * third, (index + 1) * third)
            continue

        if ".attention.o." in module_key:
            key_map[module_key.replace(".attention.o.", ".attention.to_out.0.")] = key
            continue

        key_map[module_key] = key

    return key_map, row_ranges, dropped_reference


def text_encoder_key_plan(keys) -> dict[str, str]:
    """Comfy/transformers key -> ``Qwen3VLModel`` key, dropping ``lm_head``."""
    key_map: dict[str, str] = {}
    for key in keys:
        if key.endswith(_NON_MODULE_SUFFIXES) or key.startswith("lm_head."):
            continue
        target = key
        for comfy_prefix, transformers_prefix in _TEXT_ENCODER_PREFIXES:
            if key.startswith(comfy_prefix):
                target = transformers_prefix + key[len(comfy_prefix):]
                break
        key_map[target] = key
    return key_map


def transformer_state_dict_to_diffusers(state_dict: dict[str, Tensor]) -> tuple[dict[str, Tensor], int]:
    """Native/Comfy layout -> diffusers layout. Returns (state_dict, dropped_ref_tensors)."""
    key_map, row_ranges, dropped_reference = transformer_key_plan(
        {key: tuple(value.shape) for key, value in state_dict.items()})

    out: dict[str, Tensor] = {}
    for target, source in key_map.items():
        value = state_dict[source]
        rows = row_ranges.get(target)
        out[target] = value[rows[0]:rows[1]] if rows is not None else value

    return out, dropped_reference


def transformer_config_from_state_dict(state_dict: dict) -> dict:
    """Derive ``Ideogram4Transformer2DModel`` constructor args from the weights.

    Accepts tensors or plain shape tuples (see ``read_checkpoint_shapes``), with or
    without a comfy repack's top prefix. ``in_channels`` is read from
    ``input_proj`` and then cross-checked against ``final_layer``: a mismatch means
    this is a different variant, and building the module anyway would only fail
    later inside the load.
    """
    prefix = _transformer_prefix(state_dict.keys())
    if prefix is not None:
        state_dict = {key[len(prefix):]: value for key, value in state_dict.items()}

    try:
        input_proj = _shape_of(state_dict["input_proj.weight"])
        head_norm = _shape_of(state_dict["layers.0.attention.norm_q.weight"])
        intermediate = _shape_of(state_dict["layers.0.feed_forward.w1.weight"])
        adaln_proj = _shape_of(state_dict["adaln_proj.weight"])
        llm_cond_proj = _shape_of(state_dict["llm_cond_proj.weight"])
        final_linear = _shape_of(state_dict["final_layer.linear.weight"])
    except KeyError as e:
        raise ValueError(f"not an Ideogram transformer checkpoint: missing {e.args[0]}") from None

    emb_dim, weight_in_channels = input_proj
    head_dim = head_norm[0]
    if emb_dim % head_dim != 0:
        raise ValueError(f"hidden size {emb_dim} is not a multiple of head dim {head_dim}")

    if final_linear[0] != weight_in_channels:
        raise ValueError(
            f"final layer outputs {final_linear[0]} channels but the input projection takes "
            f"{weight_in_channels}"
        )

    num_layers = len({int(key.split(".")[1]) for key in state_dict if key.startswith("layers.")})

    return {
        "in_channels": weight_in_channels,
        "num_layers": num_layers,
        "attention_head_dim": head_dim,
        "num_attention_heads": emb_dim // head_dim,
        "intermediate_size": intermediate[0],
        "adaln_dim": adaln_proj[0],
        "llm_features_dim": llm_cond_proj[1],
    }


def vae_config_from_state_dict(state_dict: dict[str, Tensor]) -> dict:
    """Derive an ``AutoencoderKLFlux2`` config from a VAE checkpoint's weights.

    The FLUX.2 VAE has no config file in a single-file release, and pointing at
    the gated base repository just for the config would defeat the purpose. Every
    field below is pinned by a tensor shape except ``norm_num_groups``, which
    GroupNorm does not store; 32 is the architecture's value.
    """
    try:
        conv_in = state_dict["encoder.conv_in.weight"]
        conv_out = state_dict["decoder.conv_out.weight"]
        quant_conv = state_dict.get("quant_conv.weight")
        post_quant_conv = state_dict.get("post_quant_conv.weight")
        bn_mean = state_dict["bn.running_mean"]
    except KeyError as e:
        raise ValueError(f"not a FLUX.2 VAE checkpoint: missing {e.args[0]}") from None

    block_channels = []
    level = 0
    while f"encoder.down_blocks.{level}.resnets.0.conv1.weight" in state_dict:
        block_channels.append(state_dict[f"encoder.down_blocks.{level}.resnets.0.conv1.weight"].shape[0])
        level += 1
    if not block_channels:
        raise ValueError("VAE checkpoint has no encoder blocks")

    layers_per_block = 0
    while f"encoder.down_blocks.0.resnets.{layers_per_block}.conv1.weight" in state_dict:
        layers_per_block += 1

    latent_channels = (
        quant_conv.shape[0] // 2 if quant_conv is not None
        else post_quant_conv.shape[0] if post_quant_conv is not None
        else conv_out.shape[1]
    )
    patch_area = bn_mean.shape[0] // latent_channels
    patch_size = (1, patch_area) if patch_area != 4 else (2, 2)

    return {
        "in_channels": conv_in.shape[1],
        "out_channels": conv_out.shape[0],
        "down_block_types": ("DownEncoderBlock2D",) * len(block_channels),
        "up_block_types": ("UpDecoderBlock2D",) * len(block_channels),
        "block_out_channels": tuple(block_channels),
        "layers_per_block": max(layers_per_block, 1),
        "latent_channels": latent_channels,
        "patch_size": patch_size,
        "use_quant_conv": quant_conv is not None,
        "use_post_quant_conv": post_quant_conv is not None,
    }


def text_encoder_state_dict_to_transformers(state_dict: dict[str, Tensor]) -> dict[str, Tensor]:
    """Comfy Qwen3-VL layout -> transformers' ``Qwen3VLModel`` layout.

    Comfy names the language model ``model.*`` (the causal-LM naming) while the
    base ``Qwen3VLModel`` keeps it under ``language_model.*``; ``lm_head`` has no
    counterpart and is dropped. Keys already in transformers layout pass through.
    """
    key_map = text_encoder_key_plan(state_dict.keys())
    return {target: state_dict[source] for target, source in key_map.items()}
