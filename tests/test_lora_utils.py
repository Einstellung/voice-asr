"""Offline unit tests for lora_utils.py."""
from __future__ import annotations

import json
import sys
import tempfile
import unittest
from pathlib import Path

import torch
import torch.nn as nn
from safetensors.torch import save_file

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from lora_utils import merge_lora_dir


def _write_adapter(
    adapter_dir: Path,
    tensors: dict[str, torch.Tensor],
    *,
    r: int = 4,
    lora_alpha: int = 8,
    use_dora: bool = False,
) -> None:
    adapter_dir.mkdir(parents=True, exist_ok=True)
    cfg = {
        "peft_type": "LORA",
        "r": r,
        "lora_alpha": lora_alpha,
        "bias": "none",
        "use_dora": use_dora,
        "use_rslora": False,
        "fan_in_fan_out": False,
    }
    (adapter_dir / "adapter_config.json").write_text(json.dumps(cfg), encoding="utf-8")
    save_file(tensors, str(adapter_dir / "adapter_model.safetensors"))


class _DummyASR(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.model = nn.Module()
        self.model.audio_tower = nn.Module()
        self.model.audio_tower.layers = nn.ModuleList([nn.Module()])
        self.model.audio_tower.layers[0].fc1 = nn.Linear(6, 10, bias=False, dtype=torch.bfloat16)
        self.model.language_model = nn.Module()
        self.model.language_model.layers = nn.ModuleList([nn.Module()])
        self.model.language_model.layers[0].proj = nn.Linear(8, 12, bias=False, dtype=torch.float32)


class LoraUtilsTests(unittest.TestCase):
    def test_merge_lora_dir_exact_values_bf16_and_fp32(self) -> None:
        torch.manual_seed(0)
        model = _DummyASR()
        w_audio_orig = model.model.audio_tower.layers[0].fc1.weight.detach().clone()
        w_llm_orig = model.model.language_model.layers[0].proj.weight.detach().clone()

        a_audio = torch.randn(4, 6, dtype=torch.float32)
        b_audio = torch.randn(10, 4, dtype=torch.float32)
        a_llm = torch.randn(4, 8, dtype=torch.float32)
        b_llm = torch.randn(12, 4, dtype=torch.float32)

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            _write_adapter(
                root / "audio_lora",
                {
                    "base_model.model.layers.0.fc1.lora_A.weight": a_audio,
                    "base_model.model.layers.0.fc1.lora_B.weight": b_audio,
                },
                r=4,
                lora_alpha=8,
            )
            _write_adapter(
                root / "llm_lora",
                {
                    "base_model.model.layers.0.proj.lora_A.weight": a_llm,
                    "base_model.model.layers.0.proj.lora_B.weight": b_llm,
                },
                r=4,
                lora_alpha=12,
            )
            counts = merge_lora_dir(model, root)

        self.assertEqual(counts, {"audio_lora": 1, "llm_lora": 1})
        expected_audio = (w_audio_orig.to(torch.float32) + (8 / 4) * (b_audio @ a_audio)).to(torch.bfloat16)
        expected_llm = w_llm_orig + (12 / 4) * (b_llm @ a_llm)
        self.assertEqual(model.model.audio_tower.layers[0].fc1.weight.dtype, torch.bfloat16)
        self.assertEqual(model.model.language_model.layers[0].proj.weight.dtype, torch.float32)
        self.assertTrue(torch.equal(model.model.audio_tower.layers[0].fc1.weight, expected_audio))
        self.assertTrue(torch.allclose(model.model.language_model.layers[0].proj.weight, expected_llm, atol=1e-6))

    def test_shape_mismatch_raises(self) -> None:
        model = _DummyASR()
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            _write_adapter(
                root / "audio_lora",
                {
                    "base_model.model.layers.0.fc1.lora_A.weight": torch.randn(4, 99),
                    "base_model.model.layers.0.fc1.lora_B.weight": torch.randn(10, 4),
                },
            )
            with self.assertRaises(ValueError):
                merge_lora_dir(model, root)

    def test_missing_dir_and_unsupported_dora_raise(self) -> None:
        model = _DummyASR()
        with self.assertRaises(FileNotFoundError):
            merge_lora_dir(model, Path("/nonexistent/lora/dir"))

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            _write_adapter(
                root / "audio_lora",
                {
                    "base_model.model.layers.0.fc1.lora_A.weight": torch.randn(4, 6),
                    "base_model.model.layers.0.fc1.lora_B.weight": torch.randn(10, 4),
                },
                use_dora=True,
            )
            with self.assertRaises(ValueError):
                merge_lora_dir(model, root)


if __name__ == "__main__":
    unittest.main()
