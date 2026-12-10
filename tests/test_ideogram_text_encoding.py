"""CPU-only equivalence tests for bucketed Ideogram cache text encoding.

Use a real, randomly initialized 65K-parameter Qwen3VLModel: no pretrained
weights, downloads, tokenizer or CUDA. Only the tapped layer indices are patched;
the causal attention, multimodal RoPE and decoder layers remain real.
"""
import unittest
from unittest.mock import Mock, patch

from modules.dataLoader.EncodeIdeogramText import EncodeIdeogramText

from mgds.pipelineModules.EncodeIdeogramText import EncodeIdeogramText as FixedEncodeIdeogramText
from mgds.pipelineModules.PruneMaskedTokens import PruneMaskedTokens

import torch

from diffusers import Ideogram4Pipeline
from diffusers.pipelines.ideogram4 import pipeline_ideogram4
from transformers import Qwen3VLConfig, Qwen3VLModel

MAX_LENGTH = 256
TAPPED_LAYERS = [0, 1, 2]


def tiny_qwen3vl():
    config = Qwen3VLConfig(
        text_config={
            'vocab_size': 128, 'hidden_size': 32, 'intermediate_size': 64,
            'num_hidden_layers': 3, 'num_attention_heads': 2,
            'num_key_value_heads': 1, 'head_dim': 16,
            'max_position_embeddings': 4096, 'pad_token_id': 0,
            'attention_dropout': 0.0,
            'rope_parameters': {
                'rope_type': 'default', 'rope_theta': 500000.0,
                'mrope_section': [2, 3, 3],
            },
        },
        vision_config={
            'depth': 1, 'hidden_size': 16, 'intermediate_size': 32,
            'num_heads': 2, 'out_hidden_size': 32,
            'num_position_embeddings': 16, 'deepstack_visual_indexes': [],
        },
    )
    model = Qwen3VLModel(config).eval().requires_grad_(False)
    # Eager CPU attention explicitly exercises the causal/padding mask.
    model.language_model.config._attn_implementation = 'eager'
    return model


def inputs(real_length, padded_length=MAX_LENGTH):
    tokens = torch.zeros(padded_length, dtype=torch.long)
    tokens[:real_length] = torch.arange(real_length) % 127 + 1
    mask = torch.zeros(padded_length, dtype=torch.long)
    mask[:real_length] = 1
    return {'tokens': tokens, 'tokens_mask': mask}


def encoder_node(klass, model, source):
    node = klass(
        tokens_name='tokens', tokens_attention_mask_in_name='tokens_mask',
        hidden_state_out_name='hidden', tokens_attention_mask_out_name='tokens_mask',
        text_encoder=model, dtype=torch.float32,
    )
    node._get_previous_item = Mock(side_effect=lambda variation, name, index: source[name])
    return node


def prune(encoded):
    node = PruneMaskedTokens('tokens', 'tokens_mask', 'hidden')
    node._get_previous_item = Mock(side_effect=lambda variation, name, index: encoded[name])
    return node.get_item(0, 0)


class IdeogramTextEncodingTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.previous_threads = torch.get_num_threads()
        torch.set_num_threads(1)
        # fork_rng prevents this test fixture from changing other tests' RNG.
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(41)
            cls.model = tiny_qwen3vl()

    @classmethod
    def tearDownClass(cls):
        del cls.model
        torch.set_num_threads(cls.previous_threads)

    def setUp(self):
        self.tap_patch = patch.object(pipeline_ideogram4, 'QWEN3_VL_ACTIVATION_LAYERS', TAPPED_LAYERS)
        self.tap_patch.start()
        self.addCleanup(self.tap_patch.stop)

    def test_bucket_boundaries_match_original_fixed_length_real_features(self):
        # 256 substitutes for the original fixed 2048 padding to keep this CPU
        # regression cheap. Both paths call the actual upstream Qwen helper.
        for n in [1, 63, 64, 65, MAX_LENGTH]:
            with self.subTest(real_length=n), torch.no_grad():
                source = inputs(n)
                original = {k: v.clone() for k, v in source.items()}
                reference = encoder_node(FixedEncodeIdeogramText, self.model, source).get_item(0, 0)
                bucket = encoder_node(EncodeIdeogramText, self.model, source).get_item(0, 0)
                length = min(MAX_LENGTH, (max(1, n) + 63) // 64 * 64)
                self.assertEqual(reference['hidden'].shape, (MAX_LENGTH, 96))
                self.assertEqual(bucket['hidden'].shape, (length, 96))
                self.assertTrue(torch.isfinite(bucket['hidden']).all())
                for name in ['tokens', 'tokens_mask']:
                    torch.testing.assert_close(bucket[name], reference[name][:length], rtol=0, atol=0)
                    torch.testing.assert_close(source[name], original[name], rtol=0, atol=0)
                torch.testing.assert_close(
                    bucket['hidden'][:n], reference['hidden'][:n], rtol=2e-5, atol=2e-6,
                )
                # The following real MGDS prune stage drops residual bucket
                # padding before writing the cache.
                compact = prune(bucket)
                expected = prune(reference)
                self.assertEqual(compact['hidden'].shape, (n, 96))
                self.assertEqual(compact['tokens_mask'].sum().item(), n)
                for name in ['tokens', 'tokens_mask', 'hidden']:
                    torch.testing.assert_close(compact[name], expected[name], rtol=2e-5, atol=2e-6)

    def test_hidden_features_interleave_hidden_dimension_then_layer(self):
        source = inputs(65)
        with torch.no_grad():
            actual = encoder_node(EncodeIdeogramText, self.model, source).get_item(0, 0)
            length = actual['tokens'].shape[0]
            selected = Ideogram4Pipeline._get_text_encoder_hidden_states(
                self.model, actual['tokens'].unsqueeze(0),
                actual['tokens_mask'].unsqueeze(0).float(), torch.arange(length).unsqueeze(0),
            )
            # Independently express [token, hidden, layer], rather than repeat
            # the encoder's [layer, batch, token, hidden] permutation.
            expected = torch.stack([state[0] for state in selected], dim=-1).flatten(start_dim=1)
            torch.testing.assert_close(actual['hidden'], expected, rtol=0, atol=0)
            for layer_index, state in enumerate(selected):
                torch.testing.assert_close(actual['hidden'][:, layer_index::3], state[0], rtol=0, atol=0)
            self.assertFalse(torch.allclose(expected, torch.cat([s[0] for s in selected], dim=-1)))

    def test_non_multiple_max_length_caps_bucket_without_losing_real_tokens(self):
        source = inputs(130, padded_length=130)
        with torch.no_grad():
            bucket = encoder_node(EncodeIdeogramText, self.model, source).get_item(0, 0)
            reference = encoder_node(FixedEncodeIdeogramText, self.model, source).get_item(0, 0)
        self.assertEqual(bucket['hidden'].shape, (130, 96))
        for name in ['tokens', 'tokens_mask', 'hidden']:
            torch.testing.assert_close(bucket[name], reference[name], rtol=0, atol=0)

    def test_all_zero_mask_encodes_minimum_bucket_and_prunes_to_empty(self):
        source = inputs(0)
        with torch.no_grad():
            bucket = encoder_node(EncodeIdeogramText, self.model, source).get_item(0, 0)
        self.assertEqual(bucket['hidden'].shape, (64, 96))
        self.assertTrue(torch.isfinite(bucket['hidden']).all())
        torch.testing.assert_close(bucket['tokens'], source['tokens'][:64], rtol=0, atol=0)
        torch.testing.assert_close(bucket['tokens_mask'], source['tokens_mask'][:64], rtol=0, atol=0)
        compact = prune(bucket)
        self.assertEqual(compact['hidden'].shape, (0, 96))
        self.assertEqual(compact['tokens'].numel(), 0)
        self.assertEqual(compact['tokens_mask'].numel(), 0)


if __name__ == '__main__':
    unittest.main()
