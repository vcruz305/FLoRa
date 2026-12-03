# FLoRa Field Guide: What We Measured, What Not to Repeat

Each lesson gives a rule, the mechanism behind it, and the evidence. Evidence tags:

- **[planner]**: reproduces analytically with `flora plan` from the repo.
- **[repo]**: reproduces with the CLI or test suite in this repository.
- **[measured]**: GPU or training benchmark result. The protocol and caveats are stated where they matter.

The C=1 decode numbers come from a 273 GB/s unified-memory desktop GPU class (`unified-273gbs`), measured in our stealth inference engine (still in development). Treat any other hardware or runtime as unverified until you re-run it.

---

## 1. Roofline physics first: C=1 vs. C≥4

**Rule.** Price the round before training. `flora plan --model-config <json> --hardware <preset>` gives the byte budget for verify and draft rounds. Price a self-draft against a standalone drafter at your real batch size, because the answer flips between C=1 and batched serving.

**Mechanism at C=1 (memory-bound) [planner].**

- Verify visits: `(U − K) + K·P` layer visits for `U` unique layers, a `K`-layer core, and `P` loop passes. For `U=24, K=8, P=3`: `16 + 24 = 40`.
- Self-draft visits: `draft_layers` or `U` by default. Here: 24 visits, about 60% of a verify round.
- A 5-layer standalone drafter reads 5 visits, about 12.5% of the verify round.
- The self-draft therefore reads 24/5 ≈ 4.8× the drafter bytes. MoE routing widens this. A draft block of `draft_k` rows touches a coupon-collector union of experts per layer, `E · (1 − (1 − k/E)^R)` for `E` experts, top-`k` routing, and `R` rows. With `E=128, k=8, R=8`, that is about 52 distinct experts per layer, so each draft layer streams about 40% of its expert weights.
- Round time is about bytes ÷ effective bandwidth. A τ gain of about 0.1 (4.4 vs. 4.3) cannot repay roughly 60% more round time. A shallow-loop 4-bit MoE therefore loses at C=1 to a 5-layer standalone drafter, while FLoRa's batched, prefill, and day-0 advantages still apply.

**Measured confirmation at C=1 [measured].** On the 273 GB/s class, with the same 24-layer looped MoE target, the self-draft took about 10–13 ms per round, against 3.2 ms for the 5-layer standalone drafter. Verify was about 37–39 ms in both arms. Using the τ values above (about 4.4 for the self-draft, 4.34 measured for the standalone), the round-time difference alone predicts roughly 90 vs. 105 tok/s. That ordering is what the planner's C=1 NO-GO reflects.

**Mechanism at batched C≥4 and long context.**

- Verify and draft rows scale with C, and the expert union saturates, so per-round fixed costs and per-stream state matter more than expert selection.
- FLoRa keeps zero per-stream draft KV. The drafter attends to the verifier's cache in place. A standalone drafter holds its own KV per stream, which grows with C × context.
- [measured] FLoRa reports +17% tok/s over a standalone drafter at C=8. Hardware and workload for this figure are not recorded in this writeup, so treat it as indicative until reproduced.
- [measured] Long context (50K–100K prefill) favors FLoRa because the standalone drafter must also prefill and absorb that context into its own KV.
- [repo] "0 B extra draft KV" holds by construction: `forward_draft` takes read-only views of `ContextState.kv_cache`.
- [measured] Slot-0 accuracy above 92% and τ of about 4.4–4.6 for the looped self-draft path.

**Measured C=1 fact that governs everything else [measured].** Verify dominates the round. For a 5-layer standalone drafter at C=1 on the 273 GB/s class, verify took about 37–39 ms of a roughly 41 ms round, with the draft at about 3.2 ms. Cutting the draft by 1.2 ms netted only about +2% tok/s. Shrink verify or raise τ; a faster drafter alone barely moves tok/s.

**Do.** Quote tok/s and verify ms, not draft ms alone. Run `flora plan` at each batch size you care about.

---

## 2. Shallow layer-stripping fails on looped models

**Rule.** For looped models, keep the draft pass on the full stack: `draft_layers` must equal `unique_layers` (the default). `flora plan` warns when `draft_layers < unique_layers` on a looped model.

**Mechanism [measured].** In a looped model, the late coda layers' KV cache was written from hidden states that went through every loop, so it lives in deep-loop latent space. A drafter that strips layers and feeds layer-0 embeddings into the coda layers queries a cache written in a different representation. Representation mismatch follows.

**Evidence [measured].** In an internal ablation, τ fell from about 4.4–4.6 (full-stack drafter) to about 2.4–3.2 when layers were stripped. The drop held even with full-rank dense replacement layers and anchor taps, so adding capacity did not repair it.

**Do.** Strip layers only on non-looped depth-skip models. There the drafter reads KV only for the layers it runs, and those entries were written by the same layers in the verifier, so the representations match. `examples/configs/layer_skip_70b.json` is that case. Do not carry a looped config's `draft_layers` over.

---

## 3. The `slot0_clean_bidir` mask

**Rule.** Row 0, the anchor that predicts slot 0, attends only to committed context and to itself, never to future mask tokens `1..k−1`. Rows `1..k−1` attend bidirectionally within the block. Use `mask_mode="slot0_clean_bidir"` (the default).

**Mechanism.** The future mask tokens are placeholders with no information about the next token. Letting the anchor attend to them perturbs its hidden state with noise that only costs accuracy at the first draft position.

**Evidence.** [repo] The mask is a boolean `[draft_k, ctx_len + draft_k]` tensor from `flora.mask.build_draft_mask`, and the property is easy to check: row 0's columns for block positions `1..k−1` are `False`, and rows `1..` see every block position. [measured] Slot-0 accuracy rose substantially with this mask. The brief did not record a magnitude, so reproduce the comparison yourself with `flora eval` under `slot0_clean_bidir` and `full_bidir`.

---

## 4. Factored Markov head with `after_correction` softcap

**Rule.** Add the rank-`r` bigram correction to the raw logits, then apply the softcap: `softcap(raw + bias)` (`softcap_mode="after_correction"`). Keep `out_proj` zero-initialized.

**Mechanism.** Parallel slots ignore that token `j+1` depends on token `j`. The factored head models that dependency with `r = 128` factors: the previous drafted token's embedding gates a projection of the draft hidden state, and `out_proj` maps the result to a vocabulary-sized bias. Training uses teacher-forced previous tokens; evaluation feeds back the drafted token slot by slot.

**Why softcap last.** The verifier's logits pass through the softcap. Putting the softcap after the correction keeps drafter logits on the verifier's scale. The other modes (`before_correction`, `none`) exist for ablations. The default is the one above.

**Why zero-init.** With `out_proj = 0`, the correction is exactly zero at step 0, so training starts from the base drafter.

**Memory [repo].** `prev_embed` and `out_proj` are each `V × r`. At `V = 200K, r = 128` that is about 25.6M parameters each, roughly 100 MB in bf16 for the pair. Keep that in mind on small devices. At serve time, the candidate-gather path reads only the K candidate rows of `out_proj`, avoiding a full-vocabulary pass.

---

## 5. Pure CE vs. mismatched-scale KL on greedy rollouts

**Rule.** Train on exact greedy self-rollouts with pure cross-entropy (`kl_weight=0.0`, the default). If you add KL (`kl_weight > 0`), the teacher and student must share the same softcap, which `FLoRaTrainer` enforces.

**Mechanism.** Acceptance under greedy verification depends only on whether the drafted token equals the verifier's argmax. Cross-entropy on the verifier's own greedy tokens optimizes exactly that. KL against a softcapped teacher, distilled into an un-softcapped student, mismatches the scales. The student's logits then lose the sharpness that argmax acceptance depends on.

**Evidence [measured].** In one comparison, 0.5·CE + 0.5·top-64 KL reached τ = 4.2885 at step 1000, versus 4.2961 for pure CE. That gap is 0.008, inside the roughly 0.007 re-evaluation noise, and the runs were not controlled: the pure-CE run also had a learning-rate restart. Pure CE stays the default because it is simpler and not worse.

---

## 6. Physical-layer vs. active-subset residual boundaries

**Rule.** Always call `is_attn_res_boundary(physical_layer_idx, n)` with the physical layer index. Never compute `idx % n` on an index into an active subset.

**Mechanism.** In models with periodic attention-residual blocks (`n_layers_per_attn_res_block = n`), the block boundary sits at physical layers where `physical % n == 0`, excluding layer 0. Index arithmetic on an active subset silently moves the boundary.

**Worked example [repo].** With `n = 4` and active physical layers `[2, 3, 4, 5, 6, 7]`, the correct boundary is physical layer 4. Using the active-subset index, position 4 in the list is physical layer 6, so the boundary moves to 6 and no error is raised.

**Test.** `is_attn_res_boundary(0, 4)` is `False`, `is_attn_res_boundary(4, 4)` is `True`, and `is_attn_res_boundary(6, 4)` is `False`.

---

## 7. The pruned draft vocabulary trap

**Rule.** Build pruned sets from training rollouts only. Evaluate coverage on held-out rollouts. Always include special and EOS token IDs. Treat coverage below 99.5% as a red flag.

**Arithmetic.** A 32K frequency-based head covers 99.17% of held-out output tokens. Each slot misses about 0.83% of the time. A round drafts about 6.4 slots, so about 5% of rounds truncate early.

**Measured τ cost [measured].** The 99.17% head cost 0.21 τ (4.34 → 4.13) with FP8 rows at C=1. In an offline evaluation with full-precision rows, the same coverage class cost 0.06 τ (4.266 → 4.203) on a different checkpoint. Expect a loss anywhere in that range depending on checkpoint and row precision. Measure it.

**Pitfalls.**

- **EOS omission.** If the stop token is missing from the keep set, the drafter can never propose it, and chains break at every end-of-sequence. `analyze_vocab_coverage(..., special_ids=[...])` includes the IDs you pass, so pass EOS.
- **Too few distinct IDs.** If training rollouts cover fewer distinct token IDs than K, frequency top-K is undefined beyond the observed set. Fill the remainder with the lowest unobserved IDs (a BPE-rank proxy). One internal run covered 36,279 distinct IDs and reached 99.42% validation coverage at K = 64K this way.
- **Identity-set sanity check first.** Before blaming quantization or coverage, run a near-full identity keep set (all IDs below the padded vocab tail) through the same pipeline. It must match the full-vocabulary τ within noise. If it still drops, suspect row extraction or readout plumbing, not coverage.
- **Savings are capped.** At C=1 on a 5-layer standalone drafter, the 32K FP8 head cut draft time from 3.17 to 1.97 ms (−38%), but lost ~0.19 τ from vocabulary misses and netted −0.6% tok/s across 3 interleaved pairs (107.4 → 106.7). Verify dominated the round, so the draft saving was outweighed by miss truncation. [measured]

**Do.** Run `flora vocab --train ... --val ... --vocab-size ... --keep-k ...` and read the coverage and truncation estimate before any pruned-head training run.

---

## 8. Already-converged standalone drafters plateau

**Rule.** Do not expect fine-tuning an already-converged standalone drafter on a small rollout set to close a gap. Budget for architecture or data changes instead.

**Evidence [measured].** Across fine-tuning variants (learning rates, loss mixes, selector losses) on a 3.4M-token rollout set, the converged 5-layer drafter gained only +0.03–0.04 τ. Our artifacts show +0.030 at full vocabulary, +0.033 at 32K, and +0.035 at 64K, from starting points of 4.266, 4.203, and 4.218.

**Do.** Use FLoRa for day-0 bringup and for the batched and long-context regimes where the standalone drafter's KV and absorb costs bite.

---

## Measurement hygiene

1. **Interleave A/B runs.** Alternate control and candidate (C, A, C, A, …). Compare steady-state medians and report the spread across pairs.
2. **Warm up and discard cold-start passes.** Cold runs after an idle GPU often distort first-pass timings and speculation statistics; always compare warmed steady-state pairs and inspect per-position accepted counts alongside τ.
3. **Wait for the GPU to be completely idle.** Confirm no lingering compute process is active and GPU memory is fully released before launching the next arm so teardown contention never skews timings.
4. **Know your noise floor.** Re-evaluating identical weights in another process moved τ by up to about 0.007. Treat differences below about 0.01 as noise. On 8 prompts, expect about ±2% noise in τ.
5. **Quote tok/s and verify ms.** Verify was over 90% of a C=1 round in our runs.
6. **Hold out a split.** A checkpoint selected on the validation set you then report is optimistic.
7. **Parity is a gate, not a result.** Greedy outputs must match the reference bit-for-bit (verification decides every committed token). A weaker drafter shows up only as lower τ and slot-0 accuracy, not as wrong output.
