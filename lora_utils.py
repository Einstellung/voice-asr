"""Pure-PyTorch PEFT LoRA merger for Qwen3-ASR (zero runtime dependency on peft)."""
from __future__ import annotations

import json
import math
import re
from pathlib import Path

import torch
from safetensors.torch import load_file

_KEY_RE = re.compile(r"^(.+)\.lora_(A|B)(?:\.[^.]+)?\.weight$")


def _lookup_pattern(pattern: dict, mod_path: str, default: float) -> float:
    if mod_path in pattern:
        return float(pattern[mod_path])
    for key, val in pattern.items():
        if mod_path.endswith(f".{key}"):
            return float(val)
    return float(default)


def _parse_lora_pairs(tensors: dict[str, torch.Tensor]) -> dict[str, dict[str, torch.Tensor]]:
    pairs: dict[str, dict[str, torch.Tensor]] = {}
    for raw_key, tensor in tensors.items():
        key = raw_key.removeprefix("base_model.model.")
        m = _KEY_RE.fullmatch(key)
        if not m:
            raise ValueError(f"Unrecognized LoRA tensor key: {raw_key!r}")
        mod_path, side = m.group(1), m.group(2)
        slot = pairs.setdefault(mod_path, {})
        if side in slot:
            raise ValueError(f"Duplicate lora_{side} tensor for module {mod_path!r}")
        slot[side] = tensor
    for mod_path, pair in pairs.items():
        if "A" not in pair or "B" not in pair:
            raise ValueError(f"Incomplete LoRA A/B pair for module {mod_path!r}: {sorted(pair)}")
    return pairs


def merge_peft_lora(root_module: torch.nn.Module, adapter_dir: Path) -> int:
    """Merge a PEFT LoRA adapter directory into `root_module` weights in-place."""
    cfg_path = adapter_dir / "adapter_config.json"
    weights_path = adapter_dir / "adapter_model.safetensors"
    cfg = json.loads(cfg_path.read_text(encoding="utf-8"))

    if cfg.get("peft_type") != "LORA":
        raise ValueError(f"Unsupported peft_type in {cfg_path}: {cfg.get('peft_type')!r}")
    for unsupported in ("use_dora", "modules_to_save", "lora_bias"):
        if cfg.get(unsupported):
            raise ValueError(f"Unsupported LoRA option {unsupported}={cfg.get(unsupported)!r} in {cfg_path}")
    if cfg.get("bias", "none") != "none":
        raise ValueError(f"Unsupported LoRA option bias={cfg.get('bias')!r} in {cfg_path}")

    r = int(cfg["r"])
    alpha = float(cfg["lora_alpha"])
    use_rslora = bool(cfg.get("use_rslora", False))
    fan_in_fan_out = bool(cfg.get("fan_in_fan_out", False))
    rank_pattern = cfg.get("rank_pattern") or {}
    alpha_pattern = cfg.get("alpha_pattern") or {}

    pairs = _parse_lora_pairs(load_file(str(weights_path), device="cpu"))
    with torch.no_grad():
        for mod_path, pair in pairs.items():
            w = root_module.get_submodule(mod_path).weight
            r_mod = _lookup_pattern(rank_pattern, mod_path, r)
            alpha_mod = _lookup_pattern(alpha_pattern, mod_path, alpha)
            scaling = alpha_mod / (math.sqrt(r_mod) if use_rslora else r_mod)

            delta = (
                pair["B"].to(device=w.device, dtype=torch.float32)
                @ pair["A"].to(device=w.device, dtype=torch.float32)
            ) * scaling
            if fan_in_fan_out:
                delta = delta.T
            if delta.shape != w.shape:
                raise ValueError(
                    f"LoRA shape mismatch for {mod_path}: delta {tuple(delta.shape)} != weight {tuple(w.shape)}"
                )
            w.data.copy_((w.data.to(torch.float32) + delta).to(w.dtype))
            del delta
    return len(pairs)


def merge_lora_dir(model: torch.nn.Module, lora_dir: Path) -> dict[str, int]:
    """Merge `audio_lora` and/or `llm_lora` subdirs from `lora_dir` into `model` in-place."""
    if not lora_dir.is_dir():
        raise FileNotFoundError(f"LoRA directory does not exist: {lora_dir}")
    targets = (
        ("audio_lora", model.model.audio_tower),
        ("llm_lora", model.model.language_model),
    )
    merged: dict[str, int] = {}
    for name, module in targets:
        subdir = lora_dir / name
        if subdir.is_dir():
            merged[name] = merge_peft_lora(module, subdir)
    if not merged:
        raise ValueError(f"No audio_lora or llm_lora subdirectory found in {lora_dir}")
    return merged
