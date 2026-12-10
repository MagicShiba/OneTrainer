"""Small real safetensors roundtrip for fused QKV streaming."""
import tempfile
import unittest
from pathlib import Path

from modules.modelLoader.mixin.HFModelLoaderMixin import stream_module_from_checkpoint
from modules.util.enum.DataType import DataType

import torch
from torch import nn

from safetensors.torch import save_file


class StreamSliceTests(unittest.TestCase):
    def test_split_fused_weight_before_hook(self):
        weight = torch.arange(48, dtype=torch.float32).reshape(12, 4)
        with tempfile.TemporaryDirectory() as directory:
            path = str(Path(directory) / 'weights.safetensors')
            save_file({'qkv': weight}, path)
            module = nn.ModuleDict({name: nn.Linear(4, 4, bias=False, device='meta') for name in ('q', 'k', 'v')})
            keys = {f'{name}.weight': 'qkv' for name in module}
            slices = {key: (i * 4, (i + 1) * 4) for i, key in enumerate(keys)}
            observed = []

            def hook(value, handle):
                observed.append(tuple(value.shape))
                return value

            stream_module_from_checkpoint(
                module, torch.device('cpu'), dict.fromkeys(keys, path),
                DataType.FLOAT_32, DataType.FLOAT_32, [], None, False,
                source_key_map=keys, tensor_slices=slices,
                tensor_hooks=dict.fromkeys(keys, hook),
            )
            self.assertEqual(observed, [(4, 4)] * 3)
            for i, layer in enumerate(module.values()):
                torch.testing.assert_close(layer.weight, weight[i * 4:(i + 1) * 4])


if __name__ == '__main__':
    unittest.main()
