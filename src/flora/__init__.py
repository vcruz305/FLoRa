"""FLoRa — Floodgates LoRA self-speculative decoding toolkit."""

from __future__ import annotations

__version__ = "0.1.0"

from .config import FLoRaConfig, HardwareSpec, LoRAConfig, MarkovConfig, ModelSpec, TrainConfig
from .mask import build_draft_mask, to_additive_mask
from .modules import FLoRaAdapterSet, FactoredMarkovHead, LowRankAdapter, is_attn_res_boundary
from .planner import HARDWARE_PRESETS, RooflineReport, plan_feasibility

try:
    from .adapters import ContextState, HFLoopedAdapter, LoopedModelAdapter, ToyLoopedTransformer
    from .data import collect_rollouts, load_rollouts
    from .eval import EvalResult, evaluate_greedy_tau
    from .exporter import export_checkpoint, load_checkpoint, verify_checkpoint
    from .trainer import FLoRaTrainer
    from .vocab import analyze_vocab_coverage, save_keep_ids
except ImportError:
    pass

__all__ = [
    "__version__",
    "ContextState",
    "EvalResult",
    "FLoRaAdapterSet",
    "FLoRaConfig",
    "FLoRaTrainer",
    "FactoredMarkovHead",
    "HARDWARE_PRESETS",
    "HFLoopedAdapter",
    "HardwareSpec",
    "LoRAConfig",
    "LoopedModelAdapter",
    "LowRankAdapter",
    "MarkovConfig",
    "ModelSpec",
    "RooflineReport",
    "ToyLoopedTransformer",
    "TrainConfig",
    "analyze_vocab_coverage",
    "build_draft_mask",
    "collect_rollouts",
    "evaluate_greedy_tau",
    "export_checkpoint",
    "is_attn_res_boundary",
    "load_checkpoint",
    "load_rollouts",
    "plan_feasibility",
    "save_keep_ids",
    "to_additive_mask",
    "verify_checkpoint",
]
