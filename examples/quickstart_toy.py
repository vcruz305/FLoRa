"""End-to-end CPU quickstart for FLoRa (plan -> collect -> train -> eval -> export -> verify)."""

from __future__ import annotations

from pathlib import Path
import tempfile

from flora import (
    FLoRaConfig,
    FLoRaTrainer,
    HARDWARE_PRESETS,
    LoRAConfig,
    MarkovConfig,
    ModelSpec,
    ToyLoopedTransformer,
    TrainConfig,
    collect_rollouts,
    evaluate_greedy_tau,
    load_rollouts,
    plan_feasibility,
    verify_checkpoint,
)


def main() -> None:
    repo_root = Path(__file__).resolve().parent.parent
    cfg_dir = repo_root / "examples" / "configs"

    print("=== 1. Feasibility Plans (No GPU Required) ===")
    for cfg_name, hw_name in [
        ("looped_3x_moe_30b.json", "unified-273gbs"),
        ("looped_12x_dense_14b.json", "workstation-1800gbs"),
        ("layer_skip_70b.json", "datacenter-8000gbs"),
    ]:
        spec = ModelSpec.from_json(cfg_dir / cfg_name)
        report = plan_feasibility(spec, HARDWARE_PRESETS[hw_name])
        print(
            f"  {spec.name:<24} @ {hw_name:<20} -> "
            f"verify={report.c1_verify_ms:.2f}ms draft={report.c1_draft_ms:.2f}ms "
            f"C=1={report.verdict_c1:<7} batched={report.verdict_batched}"
        )

    print("\n=== 2. Toy Looped Transformer End-to-End Run ===")
    model = ToyLoopedTransformer(
        vocab_size=96,
        hidden_size=48,
        n_layers=6,
        core_start=2,
        core_layers=2,
        loop_passes=3,
        num_heads=4,
        num_kv_heads=2,
        mlp_dim=96,
        num_experts=4,
        verify_top_k=2,
        n_layers_per_attn_res_block=3,
        seed=7,
    )

    with tempfile.TemporaryDirectory(prefix="flora_quickstart_") as tmp:
        tmp_path = Path(tmp)
        prompts = [
            {"prompt_ids": [1 + (i * 5 + j) % 24 for j in range(6)], "domain": "math" if i % 2 == 0 else "code"}
            for i in range(16)
        ]
        roll_path = tmp_path / "rollouts.jsonl"
        stats = collect_rollouts(model, prompts, max_new_tokens=20, out_path=roll_path)
        rows = load_rollouts(roll_path)
        train_rows, val_rows = rows[:12], rows[12:]
        print(f"  Collected {stats['sequences']} greedy rollouts ({stats['total_output_tokens']} tokens)")

        flora_cfg = FLoRaConfig(
            draft_k=5,
            mask_mode="slot0_clean_bidir",
            lora=LoRAConfig(rank=16, alpha=16.0, mlp_bypass_rank=16, router_lora_rank=8),
            markov=MarkovConfig(enabled=True, rank=24, softcap=30.0, softcap_mode="after_correction"),
            n_layers_per_attn_res_block=model.n_layers_per_attn_res_block,
        )
        train_cfg = TrainConfig(
            steps=25,
            eval_every=25,
            lr=3e-3,
            lr_min=3e-4,
            warmup_steps=5,
            batch_size=3,
            grad_accum=1,
            anchors_per_seq=6,
            kl_weight=0.0,
        )

        trainer = FLoRaTrainer(model, flora_cfg, train_cfg, device="cpu")
        summary = trainer.train(train_rows, val_rows, out_dir=tmp_path / "run")
        final_eval = evaluate_greedy_tau(model, trainer.adapters, flora_cfg, val_rows)
        verified = verify_checkpoint(summary["best_dir"])

        print(f"  Loss:  {summary['initial_loss']:.4f} -> {summary['final_loss']:.4f}")
        print(f"  Tau:   step-0={summary['baseline_tau']:.3f} -> best={summary['best_tau']:.3f} (final={final_eval.tau:.3f})")
        print(
            f"  Verified checkpoint: {verified['tensor_count']} tensors, "
            f"{verified['total_params']:,} params, sha256={verified['sha256'][:12]}..."
        )


if __name__ == "__main__":
    main()
