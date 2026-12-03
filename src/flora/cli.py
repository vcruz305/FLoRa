"""Unified `flora` CLI: plan, vocab, train, eval, export."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys
from typing import Sequence

from .adapters import HFLoopedAdapter, ToyLoopedTransformer
from .config import FLoRaConfig, HardwareSpec, LoRAConfig, MarkovConfig, ModelSpec, TrainConfig
from .data import collect_rollouts, load_rollouts
from .eval import evaluate_greedy_tau
from .exporter import load_checkpoint, verify_checkpoint
from .modules import FLoRaAdapterSet
from .planner import HARDWARE_PRESETS, plan_feasibility
from .trainer import FLoRaTrainer
from .vocab import analyze_vocab_coverage, load_keep_ids, save_keep_ids


def _build_toy_model() -> ToyLoopedTransformer:
    return ToyLoopedTransformer(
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


def _cmd_plan(args: argparse.Namespace) -> int:
    model = ModelSpec.from_json(args.model_config)
    if args.hardware in HARDWARE_PRESETS:
        hw = HARDWARE_PRESETS[args.hardware]
    else:
        hw = HardwareSpec.from_json(args.hardware)
    report = plan_feasibility(model, hw)
    if args.json:
        print(json.dumps(report.to_dict(), indent=2))
    else:
        print(report.format_table())
    return 0


def _cmd_vocab(args: argparse.Namespace) -> int:
    train_rows = load_rollouts(args.train)
    val_rows = load_rollouts(args.val)
    specials = [int(x) for x in args.special_ids.split(",") if x.strip()] if args.special_ids else []
    analysis = analyze_vocab_coverage(
        train_rows=train_rows,
        val_rows=val_rows,
        vocab_size=args.vocab_size,
        keep_sizes=[args.keep_k],
        special_ids=specials,
        draft_k=args.draft_k,
    )
    entry = analysis["by_size"][min(args.keep_k, args.vocab_size)]
    if args.out:
        save_keep_ids(
            entry["keep_ids"],
            args.out,
            metadata={"val_coverage": entry["val_coverage"], "vocab_size": args.vocab_size},
        )
    summary = {k: v for k, v in entry.items() if k != "keep_ids"}
    summary["warnings"] = analysis["warnings"]
    if args.out:
        summary["out_path"] = args.out
    print(json.dumps(summary, indent=2))
    return 0


def _cmd_train(args: argparse.Namespace) -> int:
    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)

    if args.toy:
        adapter = _build_toy_model()
        flora_cfg = FLoRaConfig(
            draft_k=args.draft_k,
            mask_mode=args.mask_mode,
            lora=LoRAConfig(rank=args.rank, alpha=float(args.rank), mlp_bypass_rank=args.rank, router_lora_rank=8),
            markov=MarkovConfig(enabled=not args.no_markov, rank=min(args.markov_rank, 32)),
            n_layers_per_attn_res_block=adapter.n_layers_per_attn_res_block,
        )
        if args.train and args.val:
            train_rows = load_rollouts(args.train)
            val_rows = load_rollouts(args.val)
        else:
            prompts = [{"prompt_ids": [1 + (i * 3 + j) % 30 for j in range(6)], "domain": "toy"} for i in range(12)]
            roll_path = out_dir / "toy_rollouts.jsonl"
            collect_rollouts(adapter, prompts, max_new_tokens=20, out_path=roll_path)
            all_rows = load_rollouts(roll_path)
            train_rows, val_rows = all_rows[:9], all_rows[9:]
    elif args.hf_model:
        adapter = HFLoopedAdapter.from_pretrained(args.hf_model)
        flora_cfg = FLoRaConfig(
            draft_k=args.draft_k,
            mask_mode=args.mask_mode,
            lora=LoRAConfig(rank=args.rank, alpha=float(args.rank), mlp_bypass_rank=args.rank),
            markov=MarkovConfig(enabled=not args.no_markov, rank=args.markov_rank),
        )
        if not args.train or not args.val:
            raise SystemExit("--hf-model requires --train and --val JSONL rollout paths")
        train_rows = load_rollouts(args.train)
        val_rows = load_rollouts(args.val)
    else:
        raise SystemExit("Specify either --toy or --hf-model <model_id>")

    train_cfg = TrainConfig(
        steps=args.steps,
        eval_every=args.eval_every,
        lr=args.lr,
        lr_min=args.lr * 0.1,
        warmup_steps=min(20, max(1, args.steps // 5)),
        batch_size=args.batch_size,
        grad_accum=args.grad_accum,
        anchors_per_seq=args.anchors,
        kl_weight=args.kl_weight,
    )
    keep_ids = load_keep_ids(args.keep_ids) if args.keep_ids else None
    trainer = FLoRaTrainer(adapter, flora_cfg, train_cfg)
    summary = trainer.train(train_rows, val_rows, out_dir=out_dir, keep_ids=keep_ids)
    print(json.dumps(summary, indent=2))
    return 0


def _cmd_eval(args: argparse.Namespace) -> int:
    if args.toy:
        adapter = _build_toy_model()
    elif args.hf_model:
        adapter = HFLoopedAdapter.from_pretrained(args.hf_model)
    else:
        raise SystemExit("Specify either --toy or --hf-model <model_id>")

    cfg, tensors = load_checkpoint(args.checkpoint)
    specs = {i: adapter.layer_specs(i) for i in range(adapter.num_layers)}
    adapters = FLoRaAdapterSet(specs, adapter.hidden_size, adapter.vocab_size, cfg)
    adapters.load_state_dict_strict(tensors)
    val_rows = load_rollouts(args.val)
    keep_ids = load_keep_ids(args.keep_ids) if args.keep_ids else None
    ev = evaluate_greedy_tau(adapter, adapters, cfg, val_rows, keep_ids=keep_ids)
    print(json.dumps(ev.to_dict(), indent=2))
    return 0


def _cmd_export(args: argparse.Namespace) -> int:
    if args.verify:
        info = verify_checkpoint(args.verify)
        print(json.dumps(info, indent=2))
        return 0
    raise SystemExit("Pass --verify <checkpoint_dir> to verify an exported FLoRa checkpoint")


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="flora",
        description="FLoRa (Floodgates LoRA): roofline planner, trainer, evaluator, and exporter",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    p_plan = sub.add_parser("plan", help="Run byte-budget roofline feasibility gate")
    p_plan.add_argument("--model-config", required=True, help="Path to ModelSpec JSON")
    p_plan.add_argument(
        "--hardware",
        default="unified-273gbs",
        help=f"Hardware preset ({', '.join(sorted(HARDWARE_PRESETS))}) or HardwareSpec JSON path",
    )
    p_plan.add_argument("--json", action="store_true", help="Print JSON output instead of table")
    p_plan.set_defaults(func=_cmd_plan)

    p_vocab = sub.add_parser("vocab", help="Analyze out-of-sample vocab coverage and export keep IDs")
    p_vocab.add_argument("--train", required=True, help="Training rollout JSONL")
    p_vocab.add_argument("--val", required=True, help="Validation rollout JSONL")
    p_vocab.add_argument("--vocab-size", type=int, required=True)
    p_vocab.add_argument("--keep-k", type=int, default=32768)
    p_vocab.add_argument("--draft-k", type=int, default=7)
    p_vocab.add_argument("--special-ids", default="", help="Comma-separated special/EOS IDs to force-include")
    p_vocab.add_argument("--out", default=None, help="Output keep-ID file (.json or .bin)")
    p_vocab.set_defaults(func=_cmd_vocab)

    p_train = sub.add_parser("train", help="Train FLoRa LoRA + Markov self-speculative adapters")
    p_train.add_argument("--toy", action="store_true", help="Run on built-in ToyLoopedTransformer")
    p_train.add_argument("--hf-model", default=None, help="Hugging Face model ID or local path")
    p_train.add_argument("--train", default=None, help="Training rollout JSONL")
    p_train.add_argument("--val", default=None, help="Validation rollout JSONL")
    p_train.add_argument("--out", required=True, help="Output run directory")
    p_train.add_argument("--steps", type=int, default=25)
    p_train.add_argument("--eval-every", type=int, default=25)
    p_train.add_argument("--lr", type=float, default=1e-3)
    p_train.add_argument("--batch-size", type=int, default=2)
    p_train.add_argument("--grad-accum", type=int, default=1)
    p_train.add_argument("--anchors", type=int, default=8)
    p_train.add_argument("--draft-k", type=int, default=6)
    p_train.add_argument("--rank", type=int, default=16)
    p_train.add_argument("--markov-rank", type=int, default=32)
    p_train.add_argument("--mask-mode", default="slot0_clean_bidir")
    p_train.add_argument("--kl-weight", type=float, default=0.0)
    p_train.add_argument("--no-markov", action="store_true")
    p_train.add_argument("--keep-ids", default=None)
    p_train.set_defaults(func=_cmd_train)

    p_eval = sub.add_parser("eval", help="Evaluate exact greedy speculative tau on validation rollouts")
    p_eval.add_argument("--toy", action="store_true")
    p_eval.add_argument("--hf-model", default=None)
    p_eval.add_argument("--checkpoint", required=True)
    p_eval.add_argument("--val", required=True)
    p_eval.add_argument("--keep-ids", default=None)
    p_eval.set_defaults(func=_cmd_eval)

    p_exp = sub.add_parser("export", help="Verify exported FLoRa safetensors checkpoint")
    p_exp.add_argument("--verify", required=True, help="Checkpoint directory to verify")
    p_exp.set_defaults(func=_cmd_export)

    return parser


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    return int(args.func(args))


if __name__ == "__main__":
    sys.exit(main())
