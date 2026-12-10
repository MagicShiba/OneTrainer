"""Frozen text-projection snapshots for Ideogram text caching."""
import copy

from modules.util.ModuleFilter import ModuleFilter

from torch import nn

TEXT_FEATURES = 'text_encoder_hidden_state'
PROJECTED_TEXT_FEATURES = 'projected_text_features'
_PROJECTION_NAMES = ('llm_cond_norm', 'llm_cond_proj')


def projection_cache_reason(model, config) -> str | None:
    """Use the effective training layers, not the UI preset label."""
    if not config.latent_caching:
        return 'latent caching is disabled'
    filters = ModuleFilter.create(config)
    if any(f.matches(name) for f in filters for name in _PROJECTION_NAMES):
        return 'the effective layer filter includes the text projection'
    modules = [getattr(model.transformer, name) for name in _PROJECTION_NAMES]
    if any(p.requires_grad for module in modules for p in module.parameters()):
        return 'text normalization/projection parameters require gradients'
    if model.transformer_lora is not None:
        for adapter in model.transformer_lora.lora_modules.values():
            original = getattr(adapter, '_orig_module', None)
            if original and any(original[0] is module for module in modules):
                return 'an installed PEFT adapter targets the text projection'
    # These wrappers live outside the module tree; copying only the module
    # would not produce an independent snapshot of a custom training adapter.
    if model.training_adapter is not None and model.training_adapter.targets_any(modules):
        return 'the training adapter targets the text projection'
    return None


def _cpu_copy(module: nn.Module) -> nn.Module:
    # Copy large CUDA parameters straight to CPU, without a temporary GPU copy.
    memo = {}
    for p in module.parameters():
        memo[id(p)] = nn.Parameter(p.detach().to('cpu', copy=True), requires_grad=False)
    for b in module.buffers():
        memo[id(b)] = b.detach().to('cpu', copy=True)
    return copy.deepcopy(module, memo).eval().requires_grad_(False)


def create_projection_snapshot(model):
    """Keep just the frozen input projection when the full DiT is evicted."""
    return nn.Sequential(*[_cpu_copy(getattr(model.transformer, n)) for n in _PROJECTION_NAMES]).eval()
