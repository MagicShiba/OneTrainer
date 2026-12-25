"""CPU-only regression tests for Ideogram packed-latent normalization and schedule helpers."""
import math
import unittest

from modules.model.IdeogramModel import IdeogramModel
from modules.util.enum.ModelType import ModelType
from modules.util.ideogram_latent_norm import IDEOGRAM_LATENT_SCALE, IDEOGRAM_LATENT_SHIFT

import torch


class IdeogramLatentNormTests(unittest.TestCase):
    def setUp(self):
        self.model = IdeogramModel(ModelType.IDEOGRAM_4_6)

    def test_latent_norm_tables_match_ideogram_46_packed_statistics(self):
        self.assertEqual(len(IDEOGRAM_LATENT_SHIFT), 128)
        self.assertEqual(len(IDEOGRAM_LATENT_SCALE), 128)
        self.assertAlmostEqual(IDEOGRAM_LATENT_SHIFT[0], 0.01984364, places=8)
        self.assertAlmostEqual(IDEOGRAM_LATENT_SHIFT[-1], -0.01760592, places=8)
        self.assertAlmostEqual(IDEOGRAM_LATENT_SCALE[0], 1.63933691, places=8)
        self.assertAlmostEqual(IDEOGRAM_LATENT_SCALE[-1], 1.68533454, places=8)

    def test_patchify_order_is_patch_h_patch_w_channel(self):
        raw = torch.arange(32 * 4 * 4, dtype=torch.float32).view(1, 32, 4, 4)
        packed = IdeogramModel.patchify_latents(raw)
        self.assertEqual(packed.shape, (1, 4, 128))
        # One token holds a 2x2 spatial patch with ae_ch varying fastest:
        # (patch_h, patch_w, ae_ch), matching the latent-norm table order.
        torch.testing.assert_close(packed[0, 0, :32], raw[0, :, 0, 0])
        torch.testing.assert_close(packed[0, 0, 32:64], raw[0, :, 0, 1])
        torch.testing.assert_close(packed[0, 0, 64:96], raw[0, :, 1, 0])
        torch.testing.assert_close(packed[0, 0, 96:], raw[0, :, 1, 1])

    def test_scale_and_unscale_use_ideogram_stats_on_packed_latents(self):
        torch.manual_seed(0)
        raw = torch.randn(2, 32, 8, 8)
        packed = IdeogramModel.patchify_latents(raw)
        scaled = self.model.scale_latents(packed)
        expected = (
            packed - torch.tensor(IDEOGRAM_LATENT_SHIFT)
        ) / torch.tensor(IDEOGRAM_LATENT_SCALE)
        torch.testing.assert_close(scaled, expected)
        torch.testing.assert_close(
            self.model.unscale_latents(scaled), packed, rtol=1e-5, atol=1e-6,
        )

    def test_latent_norm_does_not_depend_on_flux2_vae_bn(self):
        # Old implementation read self.vae.bn, so it could not run before VAE load.
        self.assertIsNone(self.model.vae)
        packed = torch.zeros(1, 4, 128)
        scaled = self.model.scale_latents(packed)
        expected = -torch.tensor(IDEOGRAM_LATENT_SHIFT) / torch.tensor(IDEOGRAM_LATENT_SCALE)
        torch.testing.assert_close(scaled[0, 0], expected)

    def test_timestep_shift_uses_ideogram_46_resolution_schedule(self):
        # Latent dims are 8x smaller than pixels: 64x64 latent = 512x512 pixels.
        self.assertAlmostEqual(
            self.model.calculate_timestep_shift(64, 64), math.exp(1.25), places=6,
        )
        # 1024x1024 pixels raises mu by 0.25 * ln(4).
        self.assertAlmostEqual(
            self.model.calculate_timestep_shift(128, 128),
            math.exp(1.25 + 0.25 * math.log(4.0)),
            places=6,
        )
        # The resolution term is based on total pixel count, not aspect ratio.
        self.assertAlmostEqual(
            self.model.calculate_timestep_shift(64, 128),
            math.exp(1.25 + 0.25 * math.log(2.0)),
            places=6,
        )

    def test_timestep_shift_keeps_ideogram_4_resolution_schedule(self):
        model_4 = IdeogramModel(ModelType.IDEOGRAM_4)
        self.assertAlmostEqual(model_4.calculate_timestep_shift(64, 64), 1.0, places=6)
        self.assertAlmostEqual(
            model_4.calculate_timestep_shift(128, 128),
            math.exp(0.5 * math.log(4.0)),
            places=6,
        )


if __name__ == '__main__':
    unittest.main()
