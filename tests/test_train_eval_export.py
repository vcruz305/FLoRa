"""End-to-end training, evaluation, checkpoint export/reload, and invariance tests."""

from __future__ import annotations

from pathlib import Path

import torch

from flora.adapters import ToyLoopedTransformer
from flora.config import FLoRaConfig, LoRAConfig, MarkovConfig, TrainConfig
from flora.data import collect_rollouts, load_rollouts
from flora.eval import evaluate_greedy_tau
from flora.exporter import load_checkpoint, verify_checkpoint
from flora.modules import FLoRaAdapterSet
from flora.trainer import FLoRaTrainer


def _make_model() -> ToyLoopedTransformer:
    return ToyLoopedTransformer(
        vocab_size=64,
        hidden_size=32,
        n_layers=4,
        core_start=1,
        core_layers=2,
        loop_passes=3,
        num_heads=4,
        num_kv_heads=2,
        mlp_dim=64,
        num_experts=2,
        verify_top_k=1,
        n_layers_per_attn_res_block=2,
        seed=11,
    )


def test_collect_train_eval_export_reload_parity(tmp_path: Path) -> None:
    model = _make_model()
    base_snapshot = {k: v.detach().clone() for k, v in model.state_dict().items()}

    prompts = [
        {"prompt_ids": [1 + (i * 3 + j) % 20 for j in range(5)], "domain": "code" if i % 2 == 0 else "math"}
        for i in range(10)
    ]
    roll_path = tmp_path / "rollouts.jsonl"
    stats = collect_rollouts(model, prompts, max_new_tokens=16, out_path=roll_path)
    assert stats["sequences"] == 10
    rows = load_rollouts(roll_path)
    assert len(rows) == 10

    train_rows, val_rows = rows[:7], rows[7:]
    flora_cfg = FLoRaConfig(
        draft_k=4,
        mask_mode="slot0_clean_bidir",
        lora=LoRAConfig(rank=8, alpha=8.0, mlp_bypass_rank=8, router_lora_rank=4),
        markov=MarkovConfig(enabled=True, rank=16, softcap=30.0, softcap_mode="after_correction"),
        n_layers_per_attn_res_block=2,
    )
    train_cfg = TrainConfig(
        steps=18,
        eval_every=9,
        lr=5e-3,
        lr_min=5e-4,
        warmup_steps=3,
        batch_size=3,
        grad_accum=1,
        anchors_per_seq=6,
        kl_weight=0.0,
        seed=42,
    )

    trainer = FLoRaTrainer(model, flora_cfg, train_cfg, device="cpu")
    summary = trainer.train(train_rows, val_rows, out_dir=tmp_path / "run")

    # Training loss strictly decreases
    assert summary["final_loss"] < summary["initial_loss"]

    # Base model weights remain 100% bit-identical (frozen)
    for k, v0 in base_snapshot.items():
        assert torch.equal(v0, model.state_dict()[k]), f"Base tensor {k} was modified!"

    # Exported best checkpoint verifies cleanly
    best_dir = Path(summary["best_dir"])
    v_info = verify_checkpoint(best_dir)
    assert v_info["valid"] is True
    assert v_info["tensor_count"] > 0
    assert len(v_info["sha256"]) == 64

    # Reload into a brand-new adapter set and verify exact greedy tau parity
    loaded_cfg, loaded_tensors = load_checkpoint(best_dir)
    specs = {i: model.layer_specs(i) for i in range(model.num_layers)}
    reloaded = FLoRaAdapterSet(specs, model.hidden_size, model.vocab_size, loaded_cfg)
    reloaded.load_state_dict_strict(loaded_tensors)

    ev_reloaded = evaluate_greedy_tau(model, reloaded, loaded_cfg, val_rows)
    assert ev_reloaded.tau == summary["best_tau"]
    assert ev_reloaded.total_tokens > 0
    assert ev_reloaded.total_cycles > 0
    assert set(ev_reloaded.by_domain.keys()).issubset({"code", "math"})


def test_scale_matched_kl_loss_runs_cleanly(tmp_path: Path) -> None:
    model = _make_model()
    prompts = [{"prompt_ids": [2, 4, 6, 8], "domain": "prose"} for _ in range(4)]
    roll_path = tmp_path / "kl_rollouts.jsonl"
    collect_rollouts(model, prompts, max_new_tokens=10, out_path=roll_path)
    rows = load_rollouts(roll_path)

    flora_cfg = FLoRaConfig(
        draft_k=3,
        lora=LoRAConfig(rank=4, alpha=4.0, mlp_bypass_rank=4, router_lora_rank=2),
        markov=MarkovConfig(enabled=True, rank=8),
    )
    train_cfg = TrainConfig(
        steps=4,
        eval_every=4,
        lr=1e-3,
        batch_size=2,
        grad_accum=1,
        anchors_per_seq=4,
        kl_weight=0.5,
        kl_topk=16,
    )
    trainer = FLoRaTrainer(model, flora_cfg, train_cfg, device="cpu")
    summary = trainer.train(rows[:3], rows[3:], out_dir=tmp_path / "kl_run")
    assert summary["final_loss"] is not None
    assert Path(summary["log_path"]).is_file()
