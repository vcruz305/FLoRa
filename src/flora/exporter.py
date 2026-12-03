"""Single-file safetensors checkpoint export, loading, and verification."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any

from safetensors import safe_open
from safetensors.torch import load_file, save_file
import torch

from .config import FLoRaConfig
from .modules import FLoRaAdapterSet

WEIGHTS_FILENAME = "flora_adapter.safetensors"
CONFIG_FILENAME = "flora_config.json"
EVAL_FILENAME = "eval_summary.json"

_DTYPE_MAP = {
    "bf16": torch.bfloat16,
    "bfloat16": torch.bfloat16,
    "fp16": torch.float16,
    "float16": torch.float16,
    "fp32": torch.float32,
    "float32": torch.float32,
}


def export_checkpoint(
    adapters: FLoRaAdapterSet,
    flora_cfg: FLoRaConfig,
    out_dir: str | Path,
    metadata: dict[str, Any] | None = None,
    dtype: str = "bf16",
) -> Path:
    """Export FLoRa adapter weights (`safetensors`) and config JSON."""
    if dtype not in _DTYPE_MAP:
        raise ValueError(f"Unsupported export dtype {dtype!r}; choose from {sorted(_DTYPE_MAP)}")
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)

    tensors = adapters.export_state_dict(dtype=_DTYPE_MAP[dtype])
    meta_str = {"format": "flora-v0.1", "dtype": dtype}
    save_file(tensors, str(out / WEIGHTS_FILENAME), metadata=meta_str)
    flora_cfg.to_json(out / CONFIG_FILENAME)
    if metadata is not None:
        (out / EVAL_FILENAME).write_text(json.dumps(metadata, indent=2) + "\n", encoding="utf-8")
    return out


def load_checkpoint(
    ckpt_dir: str | Path,
    adapters: FLoRaAdapterSet | None = None,
    device: torch.device | str = "cpu",
) -> tuple[FLoRaConfig, dict[str, torch.Tensor]]:
    """Load `FLoRaConfig` and adapter tensors; optionally populate `adapters` strictly."""
    d = Path(ckpt_dir)
    cfg = FLoRaConfig.from_json(d / CONFIG_FILENAME)
    tensors = load_file(str(d / WEIGHTS_FILENAME), device=str(device))
    if adapters is not None:
        adapters.load_state_dict_strict(tensors)
    return cfg, tensors


def verify_checkpoint(ckpt_dir: str | Path) -> dict[str, Any]:
    """Validate checkpoint schema, tensor loadability, NaN/Inf absence, byte size, and SHA-256."""
    d = Path(ckpt_dir)
    weights_path = d / WEIGHTS_FILENAME
    config_path = d / CONFIG_FILENAME
    if not weights_path.is_file():
        raise FileNotFoundError(f"Missing weights file: {weights_path}")
    if not config_path.is_file():
        raise FileNotFoundError(f"Missing config file: {config_path}")

    cfg = FLoRaConfig.from_json(config_path)
    sha256 = hashlib.sha256(weights_path.read_bytes()).hexdigest()
    total_bytes = weights_path.stat().st_size

    tensor_count = 0
    total_params = 0
    non_finite: list[str] = []
    dtypes: set[str] = set()

    with safe_open(str(weights_path), framework="pt", device="cpu") as fh:
        for key in fh.keys():
            t = fh.get_tensor(key)
            tensor_count += 1
            total_params += int(t.numel())
            dtypes.add(str(t.dtype))
            if not torch.isfinite(t).all():
                non_finite.append(key)

    if non_finite:
        raise ValueError(f"Checkpoint contains NaN/Inf in tensors: {non_finite[:5]}")

    return {
        "valid": True,
        "checkpoint_dir": str(d),
        "tensor_count": tensor_count,
        "total_params": total_params,
        "file_bytes": total_bytes,
        "dtypes": sorted(dtypes),
        "sha256": sha256,
        "draft_k": cfg.draft_k,
        "mask_mode": cfg.mask_mode,
        "markov_enabled": cfg.markov.enabled,
    }
