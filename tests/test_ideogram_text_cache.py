"""CPU-only regression coverage for frozen Ideogram text projection caches.

All transformers are tiny random diffusers instances; no pretrained weights or
network access are needed. FP32 equivalence tolerances allow GEMM shape changes.
"""
import tempfile
import unittest
from contextlib import nullcontext
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch

from modules.dataLoader.IdeogramBaseDataLoader import IdeogramBaseDataLoader
from modules.dataLoader.ProjectIdeogramText import ProjectIdeogramText
from modules.model.IdeogramModel import IdeogramModel
from modules.module.IdeogramTransformer import IdeogramTransformer
from modules.module.LoRAModule import LoRAModule
from modules.module.TrainingAdapter import TrainingAdapter
from modules.util.ideogram_text_cache import (
    PROJECTED_TEXT_FEATURES,
    TEXT_FEATURES,
    create_projection_snapshot,
    projection_cache_reason,
)

import torch
from torch import nn

from diffusers import Ideogram4Pipeline, Ideogram4Transformer2DModel
from diffusers.models.transformers.transformer_ideogram4 import LLM_TOKEN_INDICATOR


class Float32:
    def torch_dtype(self):
        return torch.float32

    def __str__(self):
        return 'FLOAT_32'


def tiny_transformer():
    return IdeogramTransformer(
        in_channels=4, num_layers=1, attention_head_dim=8,
        num_attention_heads=2, intermediate_size=24, adaln_dim=8,
        llm_features_dim=12, mrope_section=(2, 1, 1),
    )


def fixtures():
    transformer = tiny_transformer().requires_grad_(False)
    model = SimpleNamespace(
        transformer=transformer, text_encoder=nn.Linear(2, 2).requires_grad_(False),
        transformer_lora=None, training_adapter=None, model_type='IDEOGRAM_4_6',
        train_dtype=Float32(), autocast_context=nullcontext(),
    )
    config = SimpleNamespace(
        latent_caching=True, layer_filter='attention,feed_forward',
        layer_filter_preset='attn-mlp', layer_filter_regex=False,
    )
    return model, config


class TransformerProjectionTests(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(2026)
        self.model = tiny_transformer()
        self.model.llm_cond_norm.requires_grad_(False)
        self.model.llm_cond_proj.requires_grad_(False)
        # Nonzero bias makes masking regressions visible.
        with torch.no_grad():
            self.model.llm_cond_proj.bias.fill_(0.7)
        position, segment, indicator = Ideogram4Pipeline._prepare_ids([3, 1], 1, 2, 3, torch.device('cpu'))
        self.kwargs = {
            'hidden_states': torch.randn(2, 5, 4), 'timestep': torch.tensor([0.2, 0.7]),
            'position_ids': position, 'segment_ids': segment, 'indicator': indicator,
        }
        self.raw = torch.randn(2, 5, 12)

    def projected(self):
        with torch.no_grad():
            return self.model.llm_cond_proj(self.model.llm_cond_norm(self.raw))

    def test_raw_and_projected_outputs_and_downstream_gradients(self):
        raw = self.model(**self.kwargs, encoder_hidden_states=self.raw).sample
        raw.square().mean().backward()
        grads = {n: p.grad.clone() for n, p in self.model.named_parameters() if p.grad is not None}
        self.assertTrue(any(n.startswith('layers.') and g.abs().sum() > 0 for n, g in grads.items()))
        self.assertTrue(all(p.grad is None for p in self.model.llm_cond_proj.parameters()))
        self.model.zero_grad(set_to_none=True)
        cached = self.model(**self.kwargs, encoder_hidden_states=None, projected_text_features=self.projected()).sample
        torch.testing.assert_close(raw, cached, rtol=2e-5, atol=2e-6)
        cached.square().mean().backward()
        for name, param in self.model.named_parameters():
            if name in grads:
                self.assertIsNotNone(param.grad, name)
                torch.testing.assert_close(grads[name], param.grad, rtol=3e-5, atol=3e-6, msg=name)
            else:
                self.assertIsNone(param.grad, name)

    def test_projected_mask_removes_bias_and_arbitrary_nontext_features(self):
        projected = self.projected()
        nontext = self.kwargs['indicator'] != LLM_TOKEN_INDICATOR
        clean = projected.clone()
        clean[nontext] = 0
        dirty = projected.clone()
        dirty[nontext] = 1234
        a = self.model(**self.kwargs, encoder_hidden_states=None, projected_text_features=clean).sample
        b = self.model(**self.kwargs, encoder_hidden_states=None, projected_text_features=dirty).sample
        torch.testing.assert_close(a, b, rtol=0, atol=0)
        raw = self.model(**self.kwargs, encoder_hidden_states=self.raw).sample
        torch.testing.assert_close(raw, a, rtol=2e-5, atol=2e-6)

    def test_raw_path_is_upstream_and_preserves_tuple_return(self):
        upstream = Ideogram4Transformer2DModel.from_config(self.model.config)
        upstream.load_state_dict(self.model.state_dict())
        expected = upstream(**self.kwargs, encoder_hidden_states=self.raw, return_dict=False)[0]
        actual = self.model(**self.kwargs, encoder_hidden_states=self.raw, return_dict=False)
        self.assertIsInstance(actual, tuple)
        torch.testing.assert_close(expected, actual[0], rtol=0, atol=0)
        # Raw mode must still permit training the projection.
        self.model.llm_cond_proj.requires_grad_(True)
        self.model(**self.kwargs, encoder_hidden_states=self.raw).sample.sum().backward()
        self.assertGreater(self.model.llm_cond_proj.weight.grad.abs().sum().item(), 0)

    def test_pipeline_uses_upstream_export_class_without_changing_training_model(self):
        model = SimpleNamespace(
            transformer=self.model, unconditional_transformer=None,
            vae=None, text_encoder=None, tokenizer=None, noise_scheduler=None,
        )
        with patch('modules.model.IdeogramModel.Ideogram4Pipeline') as constructor:
            IdeogramModel.create_pipeline(model)
        view = constructor.call_args.kwargs['transformer']
        self.assertIs(type(view), Ideogram4Transformer2DModel)
        self.assertIs(type(self.model), IdeogramTransformer)
        self.assertIs(view.llm_cond_proj, self.model.llm_cond_proj)
        self.assertEqual(dict(view.config), dict(self.model.config))
        import json
        self.assertEqual(json.loads(view.to_json_string())['_class_name'], 'Ideogram4Transformer2DModel')

    def test_invalid_projected_arguments_are_rejected(self):
        with self.assertRaisesRegex(ValueError, 'either raw or projected'):
            self.model(**self.kwargs, encoder_hidden_states=self.raw, projected_text_features=self.projected())
        with self.assertRaisesRegex(ValueError, 'shape'):
            self.model(**self.kwargs, encoder_hidden_states=None, projected_text_features=torch.zeros(2, 5, 3))
        invalid = {**self.kwargs, 'hidden_states': torch.zeros(2, 5, 3)}
        with self.assertRaisesRegex(ValueError, 'last dim'):
            self.model(**invalid, encoder_hidden_states=None, projected_text_features=self.projected())


class EligibilityTests(unittest.TestCase):
    def setUp(self):
        self.model, self.config = fixtures()

    def reason(self):
        return projection_cache_reason(self.model, self.config)

    def test_effective_attn_mlp_and_full_filters_not_preset_label(self):
        self.assertIsNone(self.reason())
        self.config.layer_filter_preset = 'full'
        self.assertIsNone(self.reason())
        self.config.layer_filter_preset = 'attn-mlp'
        self.config.layer_filter = ''
        self.assertIn('layer filter', self.reason())
        self.config.layer_filter = 'llm_cond_proj'
        self.assertIn('layer filter', self.reason())

    def test_regex_filter_inclusion_and_exclusion(self):
        self.config.layer_filter_regex = True
        self.config.layer_filter = r'^(layers\.|attention|feed_forward)'
        self.assertIsNone(self.reason())
        self.config.layer_filter = r'^llm_cond_(norm|proj)$'
        self.assertIn('layer filter', self.reason())

    def test_disabled_cache_and_trainable_parameters(self):
        self.config.latent_caching = False
        self.assertIn('disabled', self.reason())
        self.config.latent_caching = True
        for module in [self.model.transformer.llm_cond_norm, self.model.transformer.llm_cond_proj]:
            with self.subTest(module=type(module).__name__):
                module.requires_grad_(True)
                self.assertIn('require gradients', self.reason())
                module.requires_grad_(False)

    def test_actual_lora_target_even_when_frozen_or_unhooked(self):
        target = self.model.transformer.llm_cond_proj
        adapter = LoRAModule('transformer.llm_cond_proj', target, rank=2, alpha=2)
        adapter.requires_grad_(False)
        self.model.transformer_lora = SimpleNamespace(lora_modules={'projection': adapter})
        self.assertIn('installed PEFT', self.reason())
        adapter.hook_to_module()
        try:
            self.assertIn('installed PEFT', self.reason())
        finally:
            adapter.remove_hook_from_module()
        self.model, self.config = fixtures()
        self.model.transformer_lora = SimpleNamespace(lora_modules={
            'block': LoRAModule('block', self.model.transformer.layers[0].attention.to_q, rank=2, alpha=2),
        })
        self.assertIsNone(self.reason())

    def make_training_adapter(self, path):
        module = self.model.transformer.get_submodule(path)
        return TrainingAdapter(self.model.transformer, {
            f'{path}.lora_A.weight': torch.randn(2, module.in_features),
            f'{path}.lora_B.weight': torch.randn(module.out_features, 2),
        })

    def test_real_training_adapter_projection_rejected_even_disabled(self):
        adapter = self.make_training_adapter('llm_cond_proj')
        self.model.training_adapter = adapter
        try:
            self.assertIn('training adapter', self.reason())
            adapter.set_enabled(False)
            self.assertIn('training adapter', self.reason())
        finally:
            adapter.remove()
        self.model.training_adapter = None

    def test_real_training_adapter_on_block_is_allowed(self):
        adapter = self.make_training_adapter('layers.0.attention.to_q')
        self.model.training_adapter = adapter
        try:
            self.assertIsNone(self.reason())
        finally:
            adapter.remove()



class SnapshotAndPipelineTests(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(19)
        self.model, self.config = fixtures()

    def test_snapshot_is_independent_cpu_frozen_and_eval(self):
        snapshot = create_projection_snapshot(self.model)
        self.assertFalse(snapshot.training)
        self.assertTrue(all(not p.requires_grad and p.device.type == 'cpu' for p in snapshot.parameters()))
        original = self.model.transformer.llm_cond_proj.weight
        self.assertNotEqual(snapshot[1].weight.data_ptr(), original.data_ptr())
        x = torch.randn(7, 12)
        expected = snapshot(x).clone()
        with torch.no_grad():
            original.add_(1)
        torch.testing.assert_close(snapshot(x), expected, rtol=0, atol=0)

    def test_dataloader_routes_projected_and_raw_cache_fields(self):
        self.config.masked_training = False
        self.config.model_type = SimpleNamespace(has_mask_input=lambda: False)
        self.model.vae = None
        loader = SimpleNamespace(
            _cache_modules_from_names=Mock(return_value=[]),
            _output_modules_from_out_names=Mock(return_value=[]),
        )
        for projected in [False, True]:
            with self.subTest(projected=projected):
                self.model.text_projection_cache = nn.Identity() if projected else None
                feature = PROJECTED_TEXT_FEATURES if projected else TEXT_FEATURES
                IdeogramBaseDataLoader._cache_modules(loader, self.config, self.model, None)
                args = loader._cache_modules_from_names.call_args.kwargs
                self.assertEqual(args['text_split_names'], ['tokens', 'tokens_mask', feature])
                self.assertNotIn('text_cache_subdir', args)
                outputs = IdeogramBaseDataLoader._output_modules(loader, self.config, self.model, None)
                self.assertEqual(outputs[0].hidden_state_name, feature)
                self.assertIn(feature, loader._output_modules_from_out_names.call_args.kwargs['output_names'])

    def test_cached_projected_features_keep_alignment_and_packed_image_zeros(self):
        self.model.text_projection_cache = create_projection_snapshot(self.model)
        cached = torch.zeros(2, 4, self.model.transformer.hidden_size)
        cached[0, :3] = torch.randn(3, cached.shape[-1])
        cached[1, :1] = torch.randn(1, cached.shape[-1])
        masks = torch.tensor([[1, 1, 1, 0], [1, 0, 0, 0]])
        aligned, lengths = IdeogramModel.encode_text(
            self.model, train_device=torch.device('cpu'), batch_size=2,
            tokens_mask=masks, text_encoder_output=cached,
        )
        self.assertEqual(lengths.tolist(), [3, 1])
        torch.testing.assert_close(aligned[0], cached[0, :3])
        torch.testing.assert_close(aligned[1, -1], cached[1, 0])
        self.assertEqual(aligned[1, :2].count_nonzero().item(), 0)
        packed = IdeogramModel.pack_llm_features(aligned, 2)
        self.assertEqual(packed.shape, (2, 5, self.model.transformer.hidden_size))
        self.assertEqual(packed[:, -2:].count_nonzero().item(), 0)

    def test_real_mgds_disk_cache_roundtrip_and_cache_hit(self):
        from mgds.LoadingPipeline import LoadingPipeline
        from mgds.PipelineModule import PipelineModule, PipelineState
        from mgds.pipelineModules.DiskCache import DiskCache
        from mgds.pipelineModules.PadMaskedTokens import PadMaskedTokens
        from mgds.pipelineModules.PruneMaskedTokens import PruneMaskedTokens
        from mgds.pipelineModuleTypes.RandomAccessPipelineModule import RandomAccessPipelineModule

        model = self.model
        model.text_projection_cache = create_projection_snapshot(model)
        source = {
            'tokens': torch.tensor([4, 5, 0, 0]),
            'tokens_mask': torch.tensor([1, 1, 0, 0]),
            TEXT_FEATURES: torch.randn(4, 12),
        }

        class Source(PipelineModule, RandomAccessPipelineModule):
            def length(self):
                return 1

            def get_inputs(self):
                return []

            def get_outputs(self):
                return list(source)

            def get_item(self, variation, index, requested_name=None):
                return source

        with tempfile.TemporaryDirectory() as directory:
            state = PipelineState(1)
            try:
                project = ProjectIdeogramText(model)
                prepare = Mock()
                cache = DiskCache(
                    directory, split_names=['tokens', 'tokens_mask', PROJECTED_TEXT_FEATURES],
                    before_cache_fun=prepare,
                )
                pad = PadMaskedTokens('tokens', 'tokens_mask', PROJECTED_TEXT_FEATURES, 4)
                pipeline = LoadingPipeline(torch.device('cpu'), [
                    Source(), PruneMaskedTokens('tokens', 'tokens_mask', TEXT_FEATURES),
                    project, cache, pad,
                ], 1, 0, state)
                pipeline.start_next_epoch()
                result = pad.get_item(0, 0)
                prepare.assert_called_once()
                self.assertEqual(result[PROJECTED_TEXT_FEATURES].shape, (4, 16))
                torch.testing.assert_close(
                    result[PROJECTED_TEXT_FEATURES][:2], model.text_projection_cache(source[TEXT_FEATURES][:2]),
                    rtol=2e-5, atol=2e-6,
                )
                self.assertEqual(result[PROJECTED_TEXT_FEATURES][2:].count_nonzero().item(), 0)
                saved = torch.load(Path(directory) / 'variation-0' / '0.pt', weights_only=True)
                self.assertNotIn(TEXT_FEATURES, saved)
                self.assertEqual(saved[PROJECTED_TEXT_FEATURES].shape, (2, 16))
                project.get_item = Mock(side_effect=AssertionError('cache hit re-encoded text'))
                pipeline.start_next_epoch()
                pad.get_item(1, 0)
                prepare.assert_called_once()
            finally:
                state.executor.shutdown(wait=True)

    def test_pipeline_projects_short_and_long_captions_and_only_real_tokens(self):
        self.model.text_projection_cache = create_projection_snapshot(self.model)
        node = ProjectIdeogramText(self.model)
        self.assertEqual(node.get_inputs(), [TEXT_FEATURES])
        self.assertEqual(node.get_outputs(), [PROJECTED_TEXT_FEATURES])
        node._get_previous_length = Mock(return_value=9)
        self.assertEqual(node.length(), 9)
        observed_lengths = []
        handle = self.model.text_projection_cache.register_forward_pre_hook(
            lambda module, args: observed_lengths.append(args[0].shape[0])
        )
        try:
            for n in [1, 5, 16, 17, 23]:
                with self.subTest(tokens=n):
                    raw = torch.randn(n, 12, dtype=torch.float64, requires_grad=True)
                    node._get_previous_item = Mock(return_value=raw)
                    output = node.get_item(2, 7, PROJECTED_TEXT_FEATURES)
                    actual = output[PROJECTED_TEXT_FEATURES]
                    self.assertEqual(actual.shape, (n, self.model.transformer.hidden_size))
                    self.assertEqual(actual.dtype, torch.float32)
                    self.assertFalse(actual.requires_grad)
                    node._get_previous_item.assert_called_once_with(2, TEXT_FEATURES, 7)
                    self.assertEqual(observed_lengths[-1], max(17, n))
                    expected = self.model.text_projection_cache(raw.detach().float())
                    torch.testing.assert_close(actual, expected, rtol=2e-5, atol=2e-6)
        finally:
            handle.remove()


class CaptionDropoutTests(unittest.TestCase):
    def test_empty_features_prepared_once_even_on_disk_cache_hit(self):
        from modules.util.enum.ModelType import ModelType

        model, config = fixtures()
        model.text_projection_cache = create_projection_snapshot(model)
        model.text_projection_cache_checked = True
        model.empty_text_features = None
        model.empty_projected_text_features = None
        model.encode_text = Mock(return_value=(torch.randn(1, 3, 12), torch.tensor([3])))
        config.model_type = ModelType.IDEOGRAM_4_6
        config.text_encoder = SimpleNamespace(dropout_probability=0.1)
        setup = SimpleNamespace(prepare_text_caching=Mock(), train_device=torch.device('cpu'))
        with patch('modules.dataLoader.IdeogramBaseDataLoader.DataLoaderText2ImageMixin._create_dataset'):
            for _ in range(2):
                IdeogramBaseDataLoader._create_dataset(None, config, model, setup, None)
        setup.prepare_text_caching.assert_called_once()
        model.encode_text.assert_called_once()
        torch.testing.assert_close(model.empty_text_features, model.encode_text.return_value[0][0])
        torch.testing.assert_close(model.empty_projected_text_features, model.text_projection_cache(model.empty_text_features))

    def test_raw_and_projected_dropout_use_real_empty_features(self):
        from random import Random

        from modules.util.enum.ModelType import ModelType

        for projected in [False, True]:
            with self.subTest(projected=projected):
                empty = torch.randn(3, 16 if projected else 12)
                model = SimpleNamespace(
                    model_type=ModelType.IDEOGRAM_4_6,
                    text_projection_cache=object() if projected else None,
                    empty_text_features=empty if not projected else None,
                    empty_projected_text_features=empty if projected else None,
                )
                raw = torch.randn(2, 2, empty.shape[-1])
                mask = torch.ones(2, 2, dtype=torch.long)
                result, lengths = IdeogramModel.encode_text(
                    model, torch.device('cpu'), rand=Random(1),
                    tokens_mask=mask, text_encoder_output=raw,
                    text_encoder_dropout_probability=1.0,
                )
                torch.testing.assert_close(result, empty.unsqueeze(0).expand(2, -1, -1))
                self.assertEqual(lengths.tolist(), [3, 3])
                self.assertEqual(mask.shape, (2, 2))
                untouched, lengths = IdeogramModel.encode_text(
                    model, torch.device('cpu'), rand=Random(1),
                    tokens_mask=mask, text_encoder_output=raw,
                    text_encoder_dropout_probability=0.0,
                )
                torch.testing.assert_close(untouched, raw)


if __name__ == '__main__':
    unittest.main()
