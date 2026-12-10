"""Tiny CPU-only component-loader regressions; no downloads or pretrained models."""
import unittest
from types import SimpleNamespace
from unittest.mock import Mock, patch

from modules.modelLoader.IdeogramModelLoader import IdeogramModelLoader, _checkpoint_tensor_hook
from modules.util.convrot_quant_util import dequantize_entry

import torch
from torch import nn

LOADER = "modules.modelLoader.IdeogramModelLoader"


class TinyQwen(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.language_model = nn.Linear(4, 2, bias=False)
        self.visual = nn.Linear(4, 2, bias=False)


class ComponentLoadingTests(unittest.TestCase):
    def test_quantized_qkv_hook_uses_presliced_codes_and_matching_scales(self):
        codes = torch.arange(48, dtype=torch.int8).reshape(12, 4)
        rows = (4, 8)
        config = {"format": "int8_tensorwise", "convrot": True, "convrot_groupsize": 4}
        for scale in (torch.arange(1, 13).float().reshape(12, 1), torch.tensor(0.25), torch.tensor([0.25])):
            with self.subTest(scale_shape=scale.shape):
                handle = SimpleNamespace(get_tensor=Mock(return_value=scale))
                actual = _checkpoint_tensor_hook(("weight_scale", config), rows)(codes[4:8], handle)
                expected = dequantize_entry(codes, scale, config, torch.float32)[4:8]
                torch.testing.assert_close(actual, expected)
                self.assertEqual(actual.shape, (4, 4))

    def test_nonquantized_qkv_needs_no_hook(self):
        loader = IdeogramModelLoader()
        with patch(LOADER + ".read_quantization_map", return_value={}):
            hooks = loader._IdeogramModelLoader__tensor_hooks("unused", {"q.weight": "qkv.weight"}, {"q.weight": (0, 4)})
        self.assertEqual(hooks, {})

    def test_file_text_encoder_removes_visual_and_checks_missing_language_weights(self):
        loader = IdeogramModelLoader()
        state = {"language_model.weight": torch.ones(2, 4), "visual.weight": torch.zeros(2, 4)}
        with (
            patch.object(loader, "_IdeogramModelLoader__read_component", return_value=state),
            patch(LOADER + ".text_encoder_state_dict_to_transformers", side_effect=lambda value: value),
            patch(LOADER + ".Qwen3VLConfig.from_pretrained", return_value=object()),
            patch(LOADER + ".Qwen3VLModel", TinyQwen),
            patch.object(loader, "_convert_transformers_sub_module_to_dtype", side_effect=lambda module, *args: module),
        ):
            model = loader._IdeogramModelLoader__load_text_encoder_file("unused", None, None)
            self.assertIsNone(model.visual)
            self.assertFalse(any(t.is_meta for t in model.parameters()))
            model.to("cpu")
            state.pop("language_model.weight")
            with self.assertRaisesRegex(ValueError, "missing tensors: language_model.weight"):
                loader._IdeogramModelLoader__load_text_encoder_file("unused", None, None)

    def test_streamed_text_encoder_filters_visual_keymap_without_meta_exemption(self):
        loader = IdeogramModelLoader()
        def finish(module, *args, **kwargs):
            self.assertIsNone(module.visual)
            self.assertEqual(kwargs["source_key_map"], {"language_model.weight": "text.weight"})
            self.assertNotIn("allow_meta_prefixes", kwargs)
            module.load_state_dict({"language_model.weight": torch.ones(2, 4)}, assign=True)
            self.assertFalse(any(t.is_meta for t in module.parameters()))
            module.to("cpu")
            return module, None

        with (
            patch.object(loader, "_resolve_single_file", return_value="unused"),
            patch(LOADER + ".read_checkpoint_shapes", return_value={}),
            patch(LOADER + ".text_encoder_key_plan", return_value={"language_model.weight": "text.weight", "visual.weight": "vision.weight"}),
            patch(LOADER + ".Qwen3VLConfig.from_pretrained", return_value=object()),
            patch(LOADER + ".Qwen3VLModel", TinyQwen),
            patch.object(loader, "_prepare_streamed_skeleton"),
            patch.object(loader, "_IdeogramModelLoader__tensor_hooks", return_value={}),
            patch.object(loader, "_finish_sub_module_load", side_effect=finish),
        ):
            loader._IdeogramModelLoader__load_text_encoder_streamed("unused", None, None)

    def test_streamed_transformer_passes_reader_row_slices(self):
        loader = IdeogramModelLoader()
        rows = {"q.weight": (0, 4)}
        with (
            patch.object(loader, "_resolve_single_file", return_value="unused"),
            patch(LOADER + ".read_checkpoint_shapes", return_value={}),
            patch(LOADER + ".transformer_config_from_state_dict", return_value={}),
            patch(LOADER + ".IdeogramTransformer", return_value=nn.Linear(1, 1)),
            patch(LOADER + ".transformer_key_plan", return_value=({"q.weight": "qkv.weight"}, rows, 0)),
            patch.object(loader, "_prepare_streamed_skeleton"),
            patch.object(loader, "_IdeogramModelLoader__tensor_hooks", return_value={}),
            patch.object(loader, "_finish_sub_module_load", return_value=(None, None)) as finish,
        ):
            loader._IdeogramModelLoader__load_transformer_streamed("unused", None, None, None)
        self.assertEqual(finish.call_args.kwargs["tensor_slices"], rows)

    def test_component_vae_uses_base_subfolder_or_override_root(self):
        for override, expected_source, expected_folder in (("", "base-repo", "vae"), ("vae-repo", "vae-repo", None)):
            with self.subTest(override=override):
                loader = IdeogramModelLoader()
                names = SimpleNamespace(base_model="base-repo", transformer_model="", text_encoder_model="", vae_model=override,
                                        include_unconditional_transformer=False)
                dtypes = SimpleNamespace(transformer=SimpleNamespace(is_gguf=lambda: False), text_encoder=None,
                                         fallback_train_dtype=None, vae=None, train_dtype=None)
                model = SimpleNamespace(materialize_fn={})
                with (
                    patch.object(loader, "_load_transformer", return_value=(None, None)),
                    patch.object(loader, "_load_text_encoder", return_value=(None, None)),
                    patch(LOADER + ".AutoTokenizer.from_pretrained"),
                    patch(LOADER + ".FlowMatchEulerDiscreteScheduler.from_pretrained"),
                    patch.object(loader, "_load_diffusers_sub_module", return_value="vae") as load,
                ):
                    loader._IdeogramModelLoader__load_component_files(model, None, dtypes, names, None, False)
                args = load.call_args.args
                self.assertEqual(args[3], expected_source)
                self.assertEqual(args[4] if len(args) > 4 else None, expected_folder)
                self.assertEqual(model.vae, "vae")


if __name__ == "__main__":
    unittest.main()
