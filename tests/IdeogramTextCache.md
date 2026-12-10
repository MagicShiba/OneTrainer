# Ideogram frozen text-projection cache

Ideogram 4 / 4.6 normally caches 53248 features per token (13 Qwen layers).
With latent caching enabled, OneTrainer automatically caches the smaller output
of the frozen input norm + projection when the actual training layer selection
allows it. The usual 4608-dimensional output is about 11.56 times smaller at the
same precision. This does not change which layers are trained.

## Selection

The effective comma-separated or regex layer filter is checked, not just the UI
preset label. `attn-mlp`, `attn-only` and `blocks` normally qualify. `full` or any
selection including `llm_cond_norm` / `llm_cond_proj` uses the original raw cache.
The code also checks the norm/projection parameters and installed PEFT targets.

The default Ideogram 4.6 training adapter targets transformer blocks and is
compatible. A custom training adapter targeting the input projection falls back
to raw caching. Sampling continues to use raw text features.

The log reports either:

- `Ideogram text cache: frozen norm+projection, 53248 -> 4608 features/token`
- `Ideogram text cache: raw encoder features (...)`

## Clear old caches before use

Both modes use the ordinary `text` cache directory. There is no separate directory
or automatic model/weight fingerprint. **Clear the existing text cache before
first using this change, and whenever changing the model, precision, adapter or
training-layer selection.** In particular, do not reuse projected caches after
switching to `full`, or raw caches after switching to projected caching. Use the
existing clear-cache option or remove the text cache before starting training.

The frozen norm/projection snapshot is copied to CPU before the complete
transformer is evicted for text encoding. Only the snapshot accompanies Qwen on
the training device; it returns to CPU when training resumes. Only real tokens
are stored, and image/padding positions are masked during prediction.

This factors out frozen computation rather than applying lossy feature
quantization. Different GEMM shapes/devices can still introduce floating-point
rounding differences. End-to-end speed depends on hardware and training settings.

## Tests

```powershell
.\.pixi\envs\cuda13\python.exe -m unittest discover -s tests -p test_ideogram_text_cache.py
```

The tests use tiny CPU models without pretrained downloads and cover raw/projected
outputs and gradients, masking, actual layer selection, adapters, frozen snapshot
independence, cache roundtrips and export compatibility.
