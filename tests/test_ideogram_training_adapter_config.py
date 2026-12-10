"""Dependency-light checks of Ideogram's TrainingAdapter/PEFT config guard.

Execute the real setup_model body with a sentinel PEFT constructor, avoiding
model imports, tensor allocation, pretrained weights, and optional dependencies.
"""
import ast
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock

from modules.util.enum.ModelType import PeftType


class PeftConstructionReached(Exception):
    pass


def setup_model_function():
    source = Path(__file__).resolve().parents[1] / "modules/modelSetup/IdeogramLoRASetup.py"
    tree = ast.parse(source.read_text(encoding="utf-8"))
    setup_class = next(node for node in tree.body if isinstance(node, ast.ClassDef) and node.name == "IdeogramLoRASetup")
    method = next(node for node in setup_class.body if isinstance(node, ast.FunctionDef) and node.name == "setup_model")
    namespace = {
        "IdeogramModel": object,
        "TrainConfig": object,
        "PeftType": PeftType,
        "LoRAModuleWrapper": Mock(side_effect=PeftConstructionReached),
    }
    exec(compile(ast.Module(body=[method], type_ignores=[]), str(source), "exec"), namespace)
    return namespace["setup_model"], namespace["LoRAModuleWrapper"]


class TrainingAdapterConfigTests(unittest.TestCase):
    def run_setup(self, adapter, peft_type, lora_decompose=False, lokr_weight_decompose=False):
        setup, wrapper = setup_model_function()
        model = SimpleNamespace(
            training_adapter=adapter, transformer=object(),
            fusion_groups=list, transformer_lora=None,
        )
        config = SimpleNamespace(
            peft_type=peft_type, lora_decompose=lora_decompose,
            lokr_weight_decompose=lokr_weight_decompose, layer_filter="",
            output_model_format=SimpleNamespace(needs_qkv_fusion=lambda: False),
        )
        return setup, wrapper, model, config

    def test_incompatible_configs_fail_before_peft_construction(self):
        for peft_type, dora, lokr_decompose in (
            (PeftType.LORA, True, False),
            (PeftType.LOKR, False, True),
        ):
            # A falsey but non-None adapter must still activate the guard.
            for adapter in (object(), False):
                with self.subTest(peft_type=peft_type, adapter=adapter):
                    setup, wrapper, model, config = self.run_setup(adapter, peft_type, dora, lokr_decompose)
                    with self.assertRaisesRegex(ValueError, "Disable the training adapter or use ordinary LoRA"):
                        setup(None, model, config)
                    wrapper.assert_not_called()
                    self.assertIsNone(model.transformer_lora)

    def test_supported_configs_reach_peft_construction(self):
        cases = [
            (object(), PeftType.LORA, False, True),
            (object(), PeftType.LOKR, True, False),
            (object(), PeftType.LOHA, True, True),
            (object(), PeftType.OFT_2, True, True),
        ]
        cases.extend((None, peft_type, True, True) for peft_type in PeftType)
        for adapter, peft_type, dora, lokr_decompose in cases:
            with self.subTest(adapter=adapter, peft_type=peft_type):
                setup, wrapper, model, config = self.run_setup(adapter, peft_type, dora, lokr_decompose)
                # OFT's separate DoRA flag must not broaden this guard either.
                config.dora_oft = True
                with self.assertRaises(PeftConstructionReached):
                    setup(None, model, config)
                wrapper.assert_called_once()


if __name__ == "__main__":
    unittest.main()
