# AGENTS.md — FLoRa (`vcruz305/FLoRa`)

Guidance for human contributors and coding agents working in this repository.

## Project Purpose

**FLoRa** (*Floodgates LoRA*) is a standalone PyTorch toolkit for planning, training, evaluating, and exporting self-speculative LoRA + factored Markov-head drafters (`arXiv:2611.33896`) for looped and depth-skip transformers.

- **Code repository:** https://github.com/vcruz305/FLoRa
- **Companion pretrained adapter & experiment artifacts:** https://huggingface.co/vcruz305/inkling2-mini-floodgates

## Repository Map

- `src/flora/config.py` — Dataclasses (`HardwareSpec`, `ModelSpec`, `LoRAConfig`, `MarkovConfig`, `FLoRaConfig`, `TrainConfig`) with JSON serialization.
- `src/flora/planner.py` — Byte-budget roofline feasibility gate (`plan_feasibility`, `HARDWARE_PRESETS`).
- `src/flora/mask.py` — Draft attention masks (`slot0_clean_bidir`, `full_bidir`, `causal`).
- `src/flora/modules.py` — `LowRankAdapter`, `FactoredMarkovHead`, `FLoRaAdapterSet`, `is_attn_res_boundary`.
- `src/flora/adapters/` — `LoopedModelAdapter` ABC, deterministic `ToyLoopedTransformer`, generic `HFLoopedAdapter`.
- `src/flora/data.py` — Rollout JSONL loader and greedy rollout collector (`collect_rollouts`).
- `src/flora/vocab.py` — Out-of-sample vocabulary coverage analyzer (`analyze_vocab_coverage`, EOS preservation, `<99.5%` warning) and `.json`/`.bin` I/O.
- `src/flora/eval.py` — Exact greedy speculative cycle simulator (`evaluate_greedy_tau`).
- `src/flora/trainer.py` — `FLoRaTrainer` (frozen base, pure CE default, scale-matched KL option, prefix-decay weighting, joint Markov loss).
- `src/flora/exporter.py` — Single-file `safetensors` checkpoint export, strict reload, and integrity verification (`verify_checkpoint`).
- `src/flora/cli.py` — Unified `flora` CLI (`plan`, `vocab`, `train`, `eval`, `export`).
- `docs/LESSONS.md` — Empirical field guide of wins and traps.
- `docs/INKLING2_BENCHMARKS.md` — Verified `Inkling-2-Mini` benchmark tables across B200, RTX PRO 6000, and GB10.
- `docs/ADAPTER_GUIDE.md` — How to add a new looped or depth-skip transformer adapter.
- `examples/` — `quickstart_toy.py` and reference `ModelSpec` JSON configs.
- `tests/` — `pytest` suite covering planner, masks, modules, adapters, training, export/reload, vocab, and CLI.

## Non-Negotiable Technical Invariants

1. **Read-only prefix KV cache:** `LoopedModelAdapter.forward_draft` must NEVER mutate `ContextState.kv_cache`. Any test touching an adapter must assert bit-identical KV tensors before and after drafting.
2. **Zero-initialized adapters:** `LowRankAdapter.B` and `FactoredMarkovHead.out_proj` must initialize to exact zeros so step-0 behavior equals the unmodified base drafter.
3. **Physical-layer residual boundaries:** Always call `is_attn_res_boundary(physical_layer_idx, n_layers_per_block)` with the physical layer index in the full base stack, never an index into a layer subset.
4. **Scale-matched distillation:** When `kl_weight > 0`, teacher and student logits must pass through identical softcapping before softmax/log-softmax.
5. **No slot-0 future leakage:** In `slot0_clean_bidir` mode, row 0 may attend only to committed prefix columns and itself — never to mask columns `1..draft_k-1`.
6. **Vocabulary pruning safety:** `analyze_vocab_coverage` must build frequency rankings strictly from training rollouts, force-include `special_ids` (such as EOS), and warn whenever held-out validation coverage is `< 99.5%`.
7. **Frozen base weights:** `FLoRaTrainer` must freeze all target model parameters and verify zero weight mutation across training steps.

## Verification Commands

Run before every commit or PR:

```bash
# 1. Full unit & end-to-end test suite
PYTHONPATH=src pytest -v

# 2. End-to-end CPU quickstart demo
PYTHONPATH=src python examples/quickstart_toy.py

# 3. Roofline planner CLI smoke check
PYTHONPATH=src python -m flora.cli plan --model-config examples/configs/looped_3x_moe_30b.json --hardware unified-273gbs
```

## Public-Hygiene Rules

Keep this repository clean and ready for public open-source release at all times:
- Never commit API keys, tokens, credentials, local absolute paths, private hostnames, internal network addresses, or cloud pod identifiers.
- Never publish unverified or fabricated benchmark numbers — every number in `docs/` must come from real runs with protocol details and caveats stated plainly.
- Keep `README.md`, `docs/INKLING2_BENCHMARKS.md`, and the companion Hugging Face repo (`vcruz305/inkling2-mini-floodgates`) cross-linked and consistent when adapter paths or benchmark tables change.
