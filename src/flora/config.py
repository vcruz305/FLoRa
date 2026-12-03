"""Dataclass configuration models for FLoRa (Floodgates LoRA)."""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
import json
from pathlib import Path
from typing import Any


@dataclass
class HardwareSpec:
    """Target hardware bandwidth and baseline standalone drafter assumptions."""

    name: str
    mem_bw_gbs: float
    peak_tflops_bf16: float = 100.0
    bw_efficiency: float = 0.80
    launch_overhead_us: float = 4.0
    standalone_draft_ms: float = 3.0
    standalone_tau: float = 4.3

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "HardwareSpec":
        return cls(**data)

    @classmethod
    def from_json(cls, path: str | Path) -> "HardwareSpec":
        return cls.from_dict(json.loads(Path(path).read_text(encoding="utf-8")))

    def to_json(self, path: str | Path) -> None:
        Path(path).write_text(json.dumps(self.to_dict(), indent=2) + "\n", encoding="utf-8")


@dataclass
class ModelSpec:
    """Architecture specification used by the roofline feasibility planner."""

    name: str
    unique_layers: int
    loop_core_layers: int
    loop_passes: int
    hidden_size: int
    vocab_size: int
    weight_bpw: float = 4.0
    is_moe: bool = False
    num_experts: int = 1
    verify_top_k: int = 1
    draft_top_k: int = 1
    expert_params_m: float = 0.0
    dense_layer_params_m: float = 0.0
    draft_layers: int | None = None
    expected_tau: float = 4.4
    draft_k: int = 7

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "ModelSpec":
        return cls(**data)

    @classmethod
    def from_json(cls, path: str | Path) -> "ModelSpec":
        return cls.from_dict(json.loads(Path(path).read_text(encoding="utf-8")))

    def to_json(self, path: str | Path) -> None:
        Path(path).write_text(json.dumps(self.to_dict(), indent=2) + "\n", encoding="utf-8")


@dataclass
class LoRAConfig:
    """LoRA adapter hyperparameters for Floodgates self-speculation."""

    rank: int = 128
    alpha: float = 128.0
    dropout: float = 0.0
    target_modules: tuple[str, ...] = ("q_proj", "k_proj", "v_proj", "o_proj")
    mlp_bypass_rank: int = 128
    router_lora_rank: int = 32
    active_layers: list[int] | None = None

    def to_dict(self) -> dict[str, Any]:
        d = asdict(self)
        d["target_modules"] = list(self.target_modules)
        return d

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "LoRAConfig":
        d = dict(data)
        if "target_modules" in d and isinstance(d["target_modules"], list):
            d["target_modules"] = tuple(d["target_modules"])
        return cls(**d)


@dataclass
class MarkovConfig:
    """Factored low-rank Markov bigram head configuration."""

    enabled: bool = True
    rank: int = 128
    softcap: float = 30.0
    softcap_mode: str = "after_correction"

    def __post_init__(self) -> None:
        valid = {"after_correction", "before_correction", "none"}
        if self.softcap_mode not in valid:
            raise ValueError(f"softcap_mode must be one of {sorted(valid)}, got {self.softcap_mode!r}")

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "MarkovConfig":
        return cls(**data)


@dataclass
class FLoRaConfig:
    """Complete Floodgates adapter and drafting configuration."""

    draft_k: int = 12
    mask_mode: str = "slot0_clean_bidir"
    draft_top_k: int | None = None
    lora: LoRAConfig = field(default_factory=LoRAConfig)
    markov: MarkovConfig = field(default_factory=MarkovConfig)
    n_layers_per_attn_res_block: int = 0
    vocab_keep_ids_path: str | None = None

    def __post_init__(self) -> None:
        valid_masks = {"slot0_clean_bidir", "full_bidir", "causal"}
        if self.mask_mode not in valid_masks:
            raise ValueError(f"mask_mode must be one of {sorted(valid_masks)}, got {self.mask_mode!r}")
        if self.draft_k < 1:
            raise ValueError(f"draft_k must be >= 1, got {self.draft_k}")

    def to_dict(self) -> dict[str, Any]:
        return {
            "draft_k": self.draft_k,
            "mask_mode": self.mask_mode,
            "draft_top_k": self.draft_top_k,
            "lora": self.lora.to_dict(),
            "markov": self.markov.to_dict(),
            "n_layers_per_attn_res_block": self.n_layers_per_attn_res_block,
            "vocab_keep_ids_path": self.vocab_keep_ids_path,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "FLoRaConfig":
        d = dict(data)
        if isinstance(d.get("lora"), dict):
            d["lora"] = LoRAConfig.from_dict(d["lora"])
        if isinstance(d.get("markov"), dict):
            d["markov"] = MarkovConfig.from_dict(d["markov"])
        return cls(**d)

    @classmethod
    def from_json(cls, path: str | Path) -> "FLoRaConfig":
        return cls.from_dict(json.loads(Path(path).read_text(encoding="utf-8")))

    def to_json(self, path: str | Path) -> None:
        Path(path).write_text(json.dumps(self.to_dict(), indent=2) + "\n", encoding="utf-8")


@dataclass
class TrainConfig:
    """Training hyperparameters for FLoRaTrainer."""

    steps: int = 4000
    eval_every: int = 500
    lr: float = 3e-4
    lr_min: float = 3e-5
    warmup_steps: int = 100
    weight_decay: float = 0.01
    grad_clip: float = 1.0
    batch_size: int = 2
    grad_accum: int = 4
    anchors_per_seq: int = 32
    prefix_decay: float = 4.0
    kl_weight: float = 0.0
    kl_topk: int = 64
    markov_loss_weight: float = 1.0
    seed: int = 42
    dtype: str = "bf16"

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "TrainConfig":
        return cls(**data)
