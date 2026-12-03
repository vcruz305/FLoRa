"""Byte-budget roofline feasibility planner for Floodgates self-speculative decoding."""

from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Any

from .config import HardwareSpec, ModelSpec

HARDWARE_PRESETS: dict[str, HardwareSpec] = {
    "unified-273gbs": HardwareSpec(
        name="unified-273gbs",
        mem_bw_gbs=273.0,
        peak_tflops_bf16=100.0,
        bw_efficiency=0.80,
        launch_overhead_us=5.0,
        standalone_draft_ms=3.14,
        standalone_tau=4.32,
    ),
    "consumer-1000gbs": HardwareSpec(
        name="consumer-1000gbs",
        mem_bw_gbs=1008.0,
        peak_tflops_bf16=330.0,
        bw_efficiency=0.82,
        launch_overhead_us=4.0,
        standalone_draft_ms=1.60,
        standalone_tau=4.40,
    ),
    "workstation-1800gbs": HardwareSpec(
        name="workstation-1800gbs",
        mem_bw_gbs=1792.0,
        peak_tflops_bf16=500.0,
        bw_efficiency=0.82,
        launch_overhead_us=3.5,
        standalone_draft_ms=1.05,
        standalone_tau=4.50,
    ),
    "datacenter-8000gbs": HardwareSpec(
        name="datacenter-8000gbs",
        mem_bw_gbs=8000.0,
        peak_tflops_bf16=2250.0,
        bw_efficiency=0.80,
        launch_overhead_us=3.0,
        standalone_draft_ms=0.55,
        standalone_tau=4.50,
    ),
}


@dataclass
class RooflineReport:
    """Analytic byte-budget feasibility report for a model/hardware pairing."""

    c1_verify_ms: float
    c1_draft_ms: float
    c1_speedup_vs_serial: float
    c1_flora_tok_s: float
    c1_standalone_tok_s: float
    c1_breakeven_tau: float
    c8_flora_advantage: str
    verdict_c1: str
    verdict_batched: str
    bottleneck_breakdown_ms: dict[str, float]
    warnings: list[str]
    recommendations: list[str]

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    def format_table(self) -> str:
        lines = [
            "FLoRa Roofline Feasibility Plan",
            "-" * 58,
            f"{'Verify pass (C=1, k+1 rows)':<34} {self.c1_verify_ms:>9.2f} ms",
            f"{'FLoRa draft pass (C=1, k rows)':<34} {self.c1_draft_ms:>9.2f} ms",
            f"{'Speedup vs serial 1-tok decode':<34} {self.c1_speedup_vs_serial:>9.2f}x",
            f"{'FLoRa C=1 projected':<34} {self.c1_flora_tok_s:>9.2f} tok/s",
            f"{'Standalone drafter C=1 baseline':<34} {self.c1_standalone_tok_s:>9.2f} tok/s",
            f"{'Break-even tau vs standalone':<34} {self.c1_breakeven_tau:>9.2f}",
            f"{'C=1 verdict vs standalone':<34} {self.verdict_c1:>12}",
            f"{'Batched (C>=4-8) verdict':<34} {self.verdict_batched:>12}",
            "",
            "Draft Breakdown (ms):",
        ]
        for k, v in self.bottleneck_breakdown_ms.items():
            lines.append(f"  - {k:<30} {v:>8.2f} ms")
        if self.warnings:
            lines.append("")
            lines.append("Warnings:")
            for w in self.warnings:
                lines.append(f"  ! {w}")
        if self.recommendations:
            lines.append("")
            lines.append("Recommendations:")
            for r in self.recommendations:
                lines.append(f"  * {r}")
        return "\n".join(lines)


def _unique_experts_per_layer(
    num_experts: int, top_k: int, rows: int, concentration: float = 0.65
) -> float:
    """Coupon-collector expectation adjusted for empirical token-locality routing."""
    if num_experts <= 1 or top_k <= 0 or rows <= 0:
        return 0.0
    p = min(1.0, top_k / float(num_experts))
    uniform_uniq = num_experts * (1.0 - (1.0 - p) ** rows)
    # Concentrated token routing lowers unique count between single-row top_k and uniform
    return top_k + concentration * max(0.0, uniform_uniq - top_k)


def plan_feasibility(model: ModelSpec, hw: HardwareSpec) -> RooflineReport:
    """Estimate C=1 and batched feasibility using an explicit byte-budget model."""
    if model.unique_layers <= 0 or model.hidden_size <= 0 or model.vocab_size <= 0:
        raise ValueError("ModelSpec dimensions (unique_layers, hidden_size, vocab_size) must be > 0")
    if model.loop_core_layers > model.unique_layers:
        raise ValueError("loop_core_layers cannot exceed unique_layers")
    if hw.mem_bw_gbs <= 0 or not (0.0 < hw.bw_efficiency <= 1.0):
        raise ValueError("HardwareSpec mem_bw_gbs must be > 0 and bw_efficiency in (0, 1]")

    eff_bw_gbs = hw.mem_bw_gbs * hw.bw_efficiency
    bytes_per_param = model.weight_bpw / 8.0
    verify_visits = (model.unique_layers - model.loop_core_layers) + (
        model.loop_core_layers * max(1, model.loop_passes)
    )
    draft_visits = model.draft_layers if model.draft_layers is not None else model.unique_layers

    # Default dense params per layer if omitted: ~12 * H^2 for dense transformer, ~4 * H^2 for MoE attn
    dense_params_m = model.dense_layer_params_m
    if dense_params_m <= 0.0:
        dense_params_m = (4.0 if model.is_moe else 12.0) * (model.hidden_size**2) / 1e6

    # Unembed head bytes (typically 5-6 bpw or weight_bpw)
    head_bpw = max(model.weight_bpw, 5.0)
    head_gb = (model.vocab_size * model.hidden_size * (head_bpw / 8.0)) / 1e9
    head_ms = (head_gb / eff_bw_gbs) * 1e3

    # Serial 1-token decode baseline
    serial_dense_gb = (verify_visits * dense_params_m * 1e6 * bytes_per_param) / 1e9
    serial_moe_gb = 0.0
    if model.is_moe:
        exp_m = model.expert_params_m if model.expert_params_m > 0 else 8.0 * (model.hidden_size**2) / 1e6
        serial_moe_gb = (verify_visits * model.verify_top_k * exp_m * 1e6 * bytes_per_param) / 1e9
    serial_launch_ms = (verify_visits * 8 * hw.launch_overhead_us) / 1e3
    serial_ms = ((serial_dense_gb + serial_moe_gb) / eff_bw_gbs) * 1e3 + head_ms + serial_launch_ms

    # Verify pass for k+1 rows
    verify_rows = model.draft_k + 1
    verify_dense_gb = serial_dense_gb
    verify_moe_gb = 0.0
    if model.is_moe:
        exp_m = model.expert_params_m if model.expert_params_m > 0 else 8.0 * (model.hidden_size**2) / 1e6
        uniq_v = _unique_experts_per_layer(model.num_experts, model.verify_top_k, verify_rows)
        verify_moe_gb = (verify_visits * uniq_v * exp_m * 1e6 * bytes_per_param) / 1e9
    verify_compute_ms = 0.0
    if hw.peak_tflops_bf16 > 0:
        active_params_g = (
            verify_visits * (dense_params_m + (model.verify_top_k * model.expert_params_m if model.is_moe else 0.0))
        ) / 1e3
        verify_compute_ms = (2.0 * active_params_g * verify_rows) / (hw.peak_tflops_bf16 * 0.5)
    c1_verify_ms = max(
        ((verify_dense_gb + verify_moe_gb) / eff_bw_gbs) * 1e3 + head_ms + serial_launch_ms,
        verify_compute_ms + head_ms,
    )

    # FLoRa draft pass for k rows
    draft_dense_gb = (draft_visits * dense_params_m * 1e6 * bytes_per_param) / 1e9
    draft_dense_ms = (draft_dense_gb / eff_bw_gbs) * 1e3

    draft_moe_ms = 0.0
    if model.is_moe:
        exp_m = model.expert_params_m if model.expert_params_m > 0 else 8.0 * (model.hidden_size**2) / 1e6
        uniq_d = _unique_experts_per_layer(model.num_experts, model.draft_top_k, model.draft_k)
        draft_moe_gb = (draft_visits * uniq_d * exp_m * 1e6 * bytes_per_param) / 1e9
        draft_moe_ms = (draft_moe_gb / eff_bw_gbs) * 1e3

    # LoRA adapters + Markov rank-128 head bytes (BF16)
    lora_params_per_layer = 6 * 2 * model.hidden_size * 128
    lora_gb = (draft_visits * lora_params_per_layer * 2.0) / 1e9
    markov_gb = (model.vocab_size * 128 * 2.0 * 2.0) / 1e9
    lora_markov_ms = ((lora_gb + markov_gb) / eff_bw_gbs) * 1e3

    # Launch / misc elementwise & attention overhead
    draft_misc_ms = (draft_visits * 14 * hw.launch_overhead_us) / 1e3
    c1_draft_ms = draft_dense_ms + draft_moe_ms + head_ms + lora_markov_ms + draft_misc_ms

    # Throughput comparison: standalone drafters incur a verify-side tap-absorb cost (~2.5% of verify)
    standalone_absorb_ms = 0.025 * c1_verify_ms
    flora_round_ms = c1_verify_ms + c1_draft_ms
    standalone_round_ms = c1_verify_ms + standalone_absorb_ms + hw.standalone_draft_ms
    c1_flora_tok_s = (model.expected_tau / flora_round_ms) * 1e3
    c1_standalone_tok_s = (hw.standalone_tau / standalone_round_ms) * 1e3
    c1_speedup_vs_serial = (model.expected_tau * serial_ms) / flora_round_ms
    c1_breakeven_tau = hw.standalone_tau * (flora_round_ms / standalone_round_ms)

    # Verdicts:
    # - C=1 compares shared-weight draft directly against a standalone 5-layer drafter
    # - Batched (C>=4-8) amortizes weight reads across streams while standalone drafters pay
    #   per-stream KV cache and verify-absorb overhead; Floodgates shines whenever verify
    #   has >= 1.5x more logical visits than draft OR C=1 already beats serial decode.
    ratio = c1_flora_tok_s / max(c1_standalone_tok_s, 1e-6)
    if ratio >= 1.03:
        verdict_c1 = "GO"
    elif ratio >= 0.97 and c1_speedup_vs_serial >= 1.8:
        verdict_c1 = "CAUTION"
    else:
        verdict_c1 = "NO-GO"

    depth_ratio = verify_visits / float(max(1, draft_visits))
    verdict_batched = "GO" if (depth_ratio >= 1.5 or c1_speedup_vs_serial >= 1.4) else "CAUTION"
    c8_flora_advantage = (
        "Strong (0 B extra draft KV cache, no verify absorb tax; beats standalone drafters at C>=4-8 and long prefill)"
        if verdict_batched == "GO"
        else "Moderate (check batched verify scaling on target hardware)"
    )

    warnings: list[str] = []
    recommendations: list[str] = []

    if model.draft_layers is not None and model.draft_layers < model.unique_layers:
        if model.loop_passes > 1:
            warnings.append(
                f"Shallow layer stripping (draft_layers={model.draft_layers} < unique_layers={model.unique_layers}) "
                "on a looped model causes latent-space mismatch against deep-loop prefix KV and typically collapses tau."
            )
        else:
            warnings.append(
                f"Depth-skipping ({model.draft_layers}/{model.unique_layers} layers) reduces draft bytes, "
                "but verify acceptance length empirically before full training."
            )

    if model.is_moe and model.loop_passes <= 3 and hw.mem_bw_gbs <= 600.0:
        warnings.append(
            f"Shallow-loop ({model.loop_passes}x) quantized MoE on {hw.mem_bw_gbs:.0f} GB/s bus: "
            f"shared-weight draft ({c1_draft_ms:.2f} ms) is {c1_draft_ms / max(hw.standalone_draft_ms, 0.1):.1f}x "
            "slower than a 5-layer standalone drafter at C=1."
        )

    if head_ms / max(c1_draft_ms, 1e-6) > 0.25 and hw.mem_bw_gbs <= 600.0:
        warnings.append(
            f"Unembed head is {100.0 * head_ms / c1_draft_ms:.0f}% of draft time ({head_ms:.2f} ms). "
            "Only prune the draft vocabulary if out-of-sample coverage is >= 99.5% (including EOS/special IDs)."
        )

    if verdict_c1 == "GO":
        recommendations.append(
            f"Proceed with FLoRa training at full draft depth ({draft_visits} layers) using slot0_clean_bidir + pure CE."
        )
    else:
        recommendations.append(
            f"At C=1 on {hw.name}, FLoRa needs tau >= {c1_breakeven_tau:.2f} to beat the standalone baseline "
            f"({c1_standalone_tok_s:.1f} tok/s). Prefer a standalone drafter for C=1 latency, or deploy FLoRa for "
            "C>=4-8 batched serving, 50K-100K+ prefill, lowest VRAM, or day-0 model bringup."
        )
    if model.is_moe and model.draft_top_k > 4:
        recommendations.append(
            f"Lower draft_top_k from {model.draft_top_k} to 4 during training/serving to shrink MoE draft bytes."
        )

    breakdown = {
        "dense_layers": round(draft_dense_ms, 3),
        "moe_routed_experts": round(draft_moe_ms, 3),
        "unembed_head": round(head_ms, 3),
        "lora_and_markov": round(lora_markov_ms, 3),
        "launch_and_misc": round(draft_misc_ms, 3),
    }

    return RooflineReport(
        c1_verify_ms=round(c1_verify_ms, 3),
        c1_draft_ms=round(c1_draft_ms, 3),
        c1_speedup_vs_serial=round(c1_speedup_vs_serial, 3),
        c1_flora_tok_s=round(c1_flora_tok_s, 2),
        c1_standalone_tok_s=round(c1_standalone_tok_s, 2),
        c1_breakeven_tau=round(c1_breakeven_tau, 3),
        c8_flora_advantage=c8_flora_advantage,
        verdict_c1=verdict_c1,
        verdict_batched=verdict_batched,
        bottleneck_breakdown_ms=breakdown,
        warnings=warnings,
        recommendations=recommendations,
    )
