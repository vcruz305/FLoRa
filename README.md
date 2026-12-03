<p align="center">
  <img src="assets/flora-banner.png" alt="FLoRa — Floodgates LoRA" width="100%">
</p>

# FLoRa — Floodgates LoRA

*Self-Speculative Decoding Feasibility Planner, Trainer & Evaluator for Looped and Depth-Skip Transformers*

FLoRa trains lightweight LoRA adapters and a factored Markov head that turn a looped or depth-skip transformer into a self-speculative drafter, following the Floodgates method of [arXiv:2611.33896](https://arxiv.org/abs/2611.33896) (*Looped Models are Fast Multi-Token Predictors*). The drafter appends a block of mask tokens to the committed prefix and proposes the whole block in one shallow pass that reads the verifier's deep prefix cache, so it adds **0 B** of draft KV cache. A mid-size target trains in about two hours on one GPU [measured]. Before you spend those GPU hours, run **`flora plan`**: a physics-first roofline gate that compares the verifier's and drafter's byte budgets on your hardware and batch regime, and tells you whether self-speculation is worth training at all.

## Quickstart

```bash
pip install -e .        # Python >= 3.10; torch>=2.2, safetensors>=0.4, numpy>=1.24
flora --help

# 1) Feasibility gate (no GPU needed)
flora plan --model-config examples/configs/looped_3x_moe_30b.json --hardware unified-273gbs

# 2) CPU end-to-end demo: plans all 3 example configs, collects greedy rollouts,
#    trains 25 steps on a toy looped model, evaluates tau, exports and verifies
python examples/quickstart_toy.py

# 3) Real workflow (toy model shown; use --hf-model <id> for Hugging Face models)
flora vocab --train rollouts/train.jsonl --val rollouts/val.jsonl --vocab-size 200064 --keep-k 32768 --out keep_ids_32k.json
flora train --toy --train rollouts/train.jsonl --val rollouts/val.jsonl --out runs/demo --steps 25
flora eval --toy --checkpoint runs/demo/best --val rollouts/val.jsonl
flora export --verify runs/demo/best
```

Rollouts are JSONL lines `{"prompt_ids": [...], "output_ids": [...], "domain": "..."}` holding the target's greedy outputs. `flora.data.collect_rollouts` writes them, and `examples/quickstart_toy.py` shows the full loop. Hugging Face models need `transformers>=4.45` and `tokenizers>=0.20`.

## Pipeline

1. **`flora plan`**: roofline gate, no GPU. Verdict `GO` / `CAUTION` / `NO-GO` at C=1, plus a batched advisory.
2. **`flora vocab`**: optional pruned draft vocabulary built from training rollouts, with out-of-sample coverage on held-out rollouts.
3. **`flora train`**: LoRA adapters and factored Markov head trained on greedy self-rollouts (pure CE by default), periodic greedy-τ evaluation, best checkpoint saved to `best/`.
4. **`flora eval`**: exact greedy speculative-decoding simulation: τ, slot-0 accuracy, per-domain τ.
5. **`flora export --verify`**: writes or validates a checkpoint: schema, tensor count, NaN/Inf, byte size, SHA-256.

## When Floodgates wins vs. when standalone drafters win

Tags: **[planner]** = analytic output of `flora plan`, reproducible here. **[measured]** = GPU benchmark result; the field guide in [docs/LESSONS.md](docs/LESSONS.md) gives the protocol and caveats.

| Regime | Verdict | Why |
|---|---|---|
| Deep loops (4×–8× core loops) | **Strong GO** | Verify cost grows with loop count while the drafter's pass stays at `unique_layers`, so the drafter's share of each round shrinks. |
| Dense, compute-bound regimes | **Strong GO** | Draft and verify share one weight set; there is no second model to stream. |
| Multi-stream batched serving (C ≥ 4–8) | **Strong GO** | Zero per-stream draft KV, so the drafter adds no per-stream memory or attention traffic. Reported +17% over a standalone drafter at C=8 [measured]. |
| Long-context prefill (50K–100K+) | **Strong GO** | The drafter reads the verifier's prefix cache in place. A standalone drafter must prefill and absorb the same context into its own KV. |
| Day-0 bringup | **GO** | No separate ~500M-token standalone drafter is needed first; FLoRa trains on the target's own greedy rollouts. |
| Shallow loops (≤3×), 4-bit quantized MoE, memory-bound C=1 decode, vs. an existing 5-layer quantized standalone drafter (DFlash-class) | **Caution / NO-GO** | The byte budget below. |

**The C=1 byte budget.** At C=1, decode is memory-bandwidth-bound, so a round costs about bytes read ÷ effective bandwidth. A 24-layer shared-weight MoE with an 8-layer core looped 3× costs `(24 − 8) + 8 × 3 = 40` layer visits per verify round. A self-draft that runs the 24-layer stack once reads 24 visits, about 60% of a verify round. A 5-layer standalone drafter reads 5 visits, about 12%. The self-draft therefore reads 4–6× the drafter bytes, and expert routing widens the gap: a draft block touches more distinct experts per layer than a 5-layer dense stack does. A τ advantage of about 0.1 cannot pay for 60% more round time, so the self-draft loses at C=1 in this regime. [planner] Exact per-config numbers come from `flora plan`.

## Reference Results: `Inkling-2-Mini` & Pretrained Adapter

We trained and benchmarked a `200 MB` BF16 Floodgates adapter (`V4-Champ`: `24L`, `draft_topk=4`, `k=12`, `Markov-128`, `slot0_clean_bidir`, 6,000 steps on 8,704 4-domain rollouts) for [`thinkingmachines/Inkling-2-Mini`](https://huggingface.co/thinkingmachines/Inkling-2-Mini).

- **Pretrained adapter weights (Hugging Face):** [`vcruz305/inkling2-mini-floodgates`](https://huggingface.co/vcruz305/inkling2-mini-floodgates) (`v4_champ_24L_top4_k12/floodgates.safetensors`)
- **Full benchmark tables & negative results:** [docs/INKLING2_BENCHMARKS.md](docs/INKLING2_BENCHMARKS.md)

Headline measured results — evaluated in our **stealth inference engine (still in development)** on a 4-bit quantized target (`8/8` bit-exact greedy SHA-256 parity across all arms) [measured]:

| Hardware & Metric | Floodgates `V4-Champ` | DSpark (`mtp.safetensors`) | DFlash2 (5L standalone) |
|---|---:|---:|---:|
| **Offline `val_128_v2` $\tau$ (`k=7` / `k=12`)** | **`4.309` / `4.616`** | `3.162` / — | — |
| **RTX PRO 6000 600W — C=1 decode (`k=7`)** | `328.44 tok/s` (`τ=4.677`) | `319.94 tok/s` (`τ=3.260`) | **`430.21 tok/s`** (`τ=4.553`) |
| **RTX PRO 6000 600W — C=8 aggregate decode** | **`591.28 tok/s`** | `588.84 tok/s` | `503.39 tok/s` |
| **RTX PRO 6000 600W — 50K / 100K prefill** | **`18,646 / 16,032 tok/s`** | `18,190 / 15,753 tok/s` | `18,563 / 15,917 tok/s` |
| **RTX PRO 6000 600W — Peak VRAM (`262K` ctx)** | **`82,007 MiB`** (`0 B` draft KV) | `85,085 MiB` | `83,211 MiB` |
| **GB10 (`273 GB/s`) — C=1 decode (`k=7`)** | `92.58 tok/s` *(32K FP8 head + pooled routing)* | `80.66–85.99 tok/s` | **`108.31 tok/s`** *(4-bit quantized)* |
| **GB10 (`273 GB/s`) — C=1 $\tau$ / slot-0 (201K)** | **`4.421` / `92.1%`** | `3.058` / `71.5%` | `4.319` / `85.4%` |

Floodgates beats DSpark everywhere (`+36–46%` offline $\tau$, `+7.7%` GB10 C=1, `+2.7%` RTX PRO 6000 C=1) and beats DFlash2 at C=8 concurrency (`+17.5%`), 50K–100K prefill, $\tau$, slot-0 accuracy, and VRAM, while DFlash2's 5-layer standalone drafter wins C=1 latency on this shallow `3×`-loop MoE. See [docs/INKLING2_BENCHMARKS.md](docs/INKLING2_BENCHMARKS.md) for per-domain breakdowns and negative results (shallow 6L/8L/12L coda stripping, 32K vocab miss truncation, and standalone fine-tune plateaus).

## Key innovations

- **`flora plan` roofline gate.** Byte-budget model of verify and draft rounds: layer visits, MoE expert unions at `draft_k` rows (coupon-collector concentration), dense and expert bytes, the unembed head, LoRA overhead. It flags shallow-layer stripping on looped models and vocab pruning on bandwidth-tight models.
- **`slot0_clean_bidir` attention mask.** Row 0, the anchor that predicts slot 0, attends only to committed context and itself, never to future mask tokens. Rows 1..k−1 attend bidirectionally inside the draft block. See `flora.mask.build_draft_mask`.
- **Factored rank-`r` Markov head.** A low-rank next-token correction over the draft logits (`prev_embed`, `hidden_proj`, zero-initialized `out_proj`, default `r = 128`). The logit softcap is applied after the correction (`softcap_mode="after_correction"`).
- **Physical-layer residual boundary guard.** `flora.modules.is_attn_res_boundary(physical_layer_idx, n)` uses the physical layer index, never an index into an active subset.
- **Pure-CE training on greedy self-rollouts.** The targets are the verifier's own greedy tokens, so cross-entropy optimizes the argmax that acceptance depends on. `kl_weight=0.0` by default.
- **Scale-matched KL option.** `kl_weight > 0` adds distillation only with identical teacher and student softcaps.
- **Out-of-sample vocab coverage diagnostics.** `flora vocab` builds top-K sets from training rollouts only, always includes special IDs, reports coverage on held-out rollouts, and warns below 99.5%.
- **Zero-initialized adapters.** `LowRankAdapter.B` and the Markov `out_proj` start at exactly zero, so the untrained drafter equals the base drafter at step 0.
- **Read-only drafting.** `forward_draft` never mutates `ContextState.kv_cache`.

## Hardware presets

`flora plan --hardware` accepts a preset name or a path to a JSON `HardwareSpec`.

| Preset | Memory bandwidth | Class |
|---|---|---|
| `unified-273gbs` | 273 GB/s | Unified-memory desktop GPU |
| `consumer-1000gbs` | ~1 TB/s | Consumer discrete GPU |
| `workstation-1800gbs` | 1.8 TB/s | Workstation GPU |
| `datacenter-8000gbs` | 8 TB/s | Datacenter GPU |

## Repository layout

- `src/flora/`: `config`, `planner`, `mask`, `modules`, `adapters` (`toy_looped`, `hf_generic`), `data`, `vocab`, `eval`, `trainer`, `exporter`, `cli`.
- `tests/`: pytest suite (optional dev dependency).
- `docs/LESSONS.md`: empirical field guide. What we measured and what not to repeat.
- `docs/INKLING2_BENCHMARKS.md`: full `Inkling-2-Mini` benchmark tables (B200, RTX PRO 6000, GB10) and negative results.
- `docs/ENGINE_INTEGRATION.md`: step-by-step guide to implementing Floodgates drafting and lossless verification in any inference engine.
- `docs/ADAPTER_GUIDE.md`: adding a looped or depth-skip architecture to FLoRa's trainer.
- `AGENTS.md`: contributor and coding-agent operating contract and verification commands.
- `examples/`: toy quickstart and three planner configs.

## Evidence and limits

- **[planner]** figures are analytic outputs of `flora plan` and reproduce from the repo. **[measured]** figures come from GPU benchmark runs, reported without the full harness. Re-run the protocol in `docs/LESSONS.md` before relying on them.
- The planner is an analytic roofline, not a kernel benchmark. Use it to decide whether to spend GPU hours, then confirm with `flora eval` on your model.
- A checkpoint selected on the same validation set that you report overstates τ. Hold out a split.
- τ is reported under greedy decoding only.
- This repository is a separate implementation of the method in arXiv:2611.33896. The paper's authors' code is linked from the paper.

## Citation

```bibtex
@article{suleymanzade2026looped,
  title   = {Looped Models are Fast Multi-Token Predictors},
  author  = {Suleymanzade, Ayhan and McLeish, Sean and Kim, Sehoon and Kim, Jinwoo and Bosselut, Antoine},
  journal = {arXiv preprint arXiv:2611.33896},
  year    = {2026}
}
```

## License

MIT License — see [LICENSE](LICENSE).
