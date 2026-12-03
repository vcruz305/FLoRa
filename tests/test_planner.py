"""Unit tests for the FLoRa roofline feasibility planner."""

from __future__ import annotations

from pathlib import Path

import pytest

from flora.config import HardwareSpec, ModelSpec
from flora.planner import HARDWARE_PRESETS, plan_feasibility

CONFIG_DIR = Path(__file__).resolve().parent.parent / "examples" / "configs"


def test_hardware_presets_complete() -> None:
    for name in ("unified-273gbs", "consumer-1000gbs", "workstation-1800gbs", "datacenter-8000gbs"):
        assert name in HARDWARE_PRESETS
        assert HARDWARE_PRESETS[name].mem_bw_gbs > 0


def test_shallow_loop_moe_unified_bus_is_nogo_c1_and_go_batched() -> None:
    model = ModelSpec.from_json(CONFIG_DIR / "looped_3x_moe_30b.json")
    report = plan_feasibility(model, HARDWARE_PRESETS["unified-273gbs"])
    assert report.verdict_c1 == "NO-GO"
    assert report.verdict_batched == "GO"
    assert report.c1_speedup_vs_serial > 1.0
    assert report.c1_breakeven_tau > model.expected_tau
    assert any("MoE" in w or "shallow" in w.lower() for w in report.warnings)
    table = report.format_table()
    assert "NO-GO" in table and "Break-even tau" in table


def test_deep_loop_dense_is_go_at_c1() -> None:
    model = ModelSpec.from_json(CONFIG_DIR / "looped_12x_dense_14b.json")
    report = plan_feasibility(model, HARDWARE_PRESETS["workstation-1800gbs"])
    assert report.verdict_c1 == "GO"
    assert report.c1_flora_tok_s > report.c1_standalone_tok_s
    assert report.c1_speedup_vs_serial > 2.0


def test_shallow_layer_stripping_emits_latent_mismatch_warning() -> None:
    model = ModelSpec(
        name="stripped-looped",
        unique_layers=24,
        loop_core_layers=12,
        loop_passes=3,
        hidden_size=2048,
        vocab_size=128000,
        draft_layers=6,
    )
    report = plan_feasibility(model, HARDWARE_PRESETS["unified-273gbs"])
    assert any("latent-space mismatch" in w for w in report.warnings)


def test_loop_passes_improve_relative_draft_share() -> None:
    base_kwargs = dict(
        name="loop-scaling",
        unique_layers=24,
        loop_core_layers=12,
        hidden_size=2048,
        vocab_size=65536,
        is_moe=False,
        dense_layer_params_m=60.0,
    )
    r2 = plan_feasibility(ModelSpec(loop_passes=2, **base_kwargs), HARDWARE_PRESETS["workstation-1800gbs"])
    r6 = plan_feasibility(ModelSpec(loop_passes=6, **base_kwargs), HARDWARE_PRESETS["workstation-1800gbs"])
    assert r6.c1_verify_ms > r2.c1_verify_ms
    assert r6.c1_draft_ms == pytest.approx(r2.c1_draft_ms, rel=1e-6)
    assert r6.c1_speedup_vs_serial > r2.c1_speedup_vs_serial


def test_invalid_specs_raise() -> None:
    with pytest.raises(ValueError):
        plan_feasibility(
            ModelSpec(name="bad", unique_layers=4, loop_core_layers=8, loop_passes=2, hidden_size=64, vocab_size=128),
            HardwareSpec(name="hw", mem_bw_gbs=500.0),
        )
