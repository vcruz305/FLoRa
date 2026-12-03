# Implementing Floodgates (`FLoRa`) in Your Inference Engine

This guide explains how to serve a `FLoRa` (`arXiv:2611.33896`) self-speculative adapter inside any custom inference runtime (vLLM, SGLang, llama.cpp, TensorRT-LLM, MLX, or a custom CUDA/Metal engine) while keeping target verification **100% lossless**.

---

## 1. Core Architectural Contract

A Floodgates drafter adds **zero extra KV cache** (`0 B`) and **never mutates verifier state**:

1. **Shared weights:** The draft pass runs the target model's own unique physical layers once (skipping extra loop iterations on looped models, or running `active_layers` on depth-skip models), adding lightweight BF16 LoRA deltas on the fly.
2. **Read-only prefix KV:** During drafting, attention reads the verifier's committed prefix KV cache (`0 .. ctx_len - 1`) in place. Draft-block keys and values (`ctx_len .. ctx_len + k - 1`) live only in ephemeral scratch buffers and are discarded after drafting.
3. **Read-only recurrent / conv state:** If your base model has short convolutions or recurrent states, read from the committed state into draft scratch without overwriting the verifier's committed state.
4. **Exact lossless verification:** The drafter only *proposes* `k` candidate tokens. The unmodified verifier runs on `[anchor, draft_0, ..., draft_{k-1}]` (`k + 1` rows) and decides every committed token, guaranteeing bit-exact greedy equivalence (and exact distribution equivalence under speculative rejection sampling).

---

## 2. One Speculative Round (Step by Step)

Assume the verifier has committed positions `0 .. ctx_len - 1` and produced `anchor_tok` at position `ctx_len`.

### Step A — Build the `k`-Row Draft Block
- Construct token IDs `[anchor_tok, mask_id, ..., mask_id]` of length `k` (`draft_k`).
- Assign positions `ctx_len, ctx_len + 1, ..., ctx_len + k - 1`.
- Embed with the base model's token embedding table.

### Step B — Apply the `slot0_clean_bidir` Mask
Build a `[k, ctx_len + k]` attention mask (`True` = attend):
- **Prefix columns `0 .. ctx_len - 1`:** `True` for all `k` draft rows.
- **Draft-block columns `ctx_len .. ctx_len + k - 1`:**
  - **Row `0`** (predicting `draft_0`): attends **only to itself** (`col == ctx_len`). Blocking columns `ctx_len + 1 .. ctx_len + k - 1` prevents noisy mask tokens from corrupting slot 0.
  - **Rows `1 .. k - 1`**: attend bidirectionally to all draft-block columns `ctx_len .. ctx_len + k - 1`.

### Step C — Single Shallow Pass Across Physical Layers
Iterate once over each physical layer `layer_idx` in `active_layers` (default `0 .. num_unique_layers - 1`):
1. **Attention-residual boundary (if applicable):** If the base model uses periodic block attention residuals (`n_layers_per_attn_res_block > 0`), check `layer_idx > 0 and (layer_idx % n == 0)` using the **physical** layer index, never an index into a subset.
2. **Projections + LoRA delta:** For each adapted projection (`q_proj`, `k_proj`, `v_proj`, `o_proj`), compute:
   ```text
   y = base_linear(x) + scale * ((x @ A.T) @ B.T)
   ```
   where `scale = alpha / rank`.
3. **Attention over `[prefix_kv, draft_kv]`:** Concatenate or two-stage attend over read-only committed `prefix_kv[layer_idx]` and ephemeral `draft_kv` using the `slot0_clean_bidir` mask. Never append `draft_kv` to the verifier's KV cache.
4. **MLP / MoE + bypass:**
   - For **MoE layers**, optionally add `router` LoRA to router logits and select `draft_topk` experts (often lower than `verify_topk`, e.g., `4` instead of `8`, to cut draft weight traffic).
   - Add `mlp_bypass` LoRA output to the MLP/MoE output before the residual add.

### Step D — Base Unembed
Run the base model's existing `final_norm` and `lm_head` on the `k` draft hidden states `h_draft[0..k-1]` to obtain raw logits `raw[0..k-1]` of shape `[k, V]` (or `[k, K_keep]` if using a pruned draft head).

### Step E — Sequential Factored Markov Walk (`k` Tiny Steps)
If `markov.enabled` is true, refine the parallel draft logits sequentially to capture token-to-token dependencies:

```python
prev = anchor_tok
draft_tokens = []
for j in range(k):
    # 1) Gate hidden projection with previous token's Markov embedding: [rank]
    gate = (h_draft[j] @ hidden_proj.T) * prev_embed[prev]
    # 2) Compute bias over either full vocab or top-C shortlist candidates:
    #    bias = gate @ out_proj.T                (full vocab)
    #    bias = gate @ out_proj[cand_ids].T      (fast top-C shortlist)
    logits_j = raw[j] + bias
    # 3) Apply logit softcap AFTER the Markov correction ("after_correction")
    if softcap > 0:
        logits_j = softcap * tanh(logits_j / softcap)
    # 4) Greedy argmax (or speculative sample)
    tok = argmax(logits_j)
    draft_tokens.append(tok)
    prev = tok
```

### Step F — Exact Lossless Verification & State Commit
1. Feed `[anchor_tok, draft_0, ..., draft_{k-1}]` (`k + 1` rows) through the **unmodified verifier** (full loop count, full `verify_topk`, standard causal mask).
2. Compare verifier predictions `v_0 .. v_{k-1}` against `draft_0 .. draft_{k-1}` (or run standard speculative rejection sampling for `temperature > 0`).
3. Let `m ∈ [0, k]` be the number of accepted draft tokens. Commit `m + 1` tokens (`draft_0 .. draft_{m-1}` plus the verifier's bonus/correction token `v_m`), keep only the verifier's KV/recurrent state through `ctx_len + m`, rewind/discard rejected rows `m + 1 .. k`, and set the next `anchor_tok = v_m`.

---

## 3. Checkpoint Format

### Standard `FLoRa` Export (`flora export`)
- **`flora_config.json`:** `draft_k`, `mask_mode`, `draft_top_k`, `lora` (`rank`, `alpha`, `target_modules`, `mlp_bypass_rank`, `router_lora_rank`, `active_layers`), `markov` (`enabled`, `rank`, `softcap`, `softcap_mode`), `n_layers_per_attn_res_block`.
- **`flora_adapter.safetensors`:** BF16/FP16/FP32 tensors keyed by physical layer index:
  - `layers.<physical_idx>.<proj>.A` (`[rank, in_features]`) and `layers.<physical_idx>.<proj>.B` (`[out_features, rank]`)
  - `markov.prev_embed.weight` (`[V, rank]`), `markov.hidden_proj.weight` (`[rank, H]`), `markov.out_proj` (`[V, rank]`)

*(If loading the reference `Inkling-2-Mini` checkpoint from [`vcruz305/inkling2-mini-floodgates`](https://huggingface.co/vcruz305/inkling2-mini-floodgates), inspect `v4_champ_24L_top4_k12/floodgates_config.json` and the `safetensors` header keys directly so your loader maps every tensor name verbatim.)*

---

## 4. High-Leverage Runtime Optimizations

1. **Shortlist Markov (`C = 256`):** Do **not** multiply `[rank]` against all `200K` rows of `out_proj` sequentially `k` times. Take the top-`256` raw logits per slot in parallel first, then run the `k`-step Markov walk over only those `256` candidate rows. This cuts Markov latency from hundreds of microseconds to tens of microseconds with negligible impact on $\tau$.
2. **Graph capture for the fixed-shape draft pass:** Capture the `k`-row draft pass in a CUDA/HIP/Metal command graph keyed by `(batch_streams, k)` using a device-resident `ctx_len` pointer so per-round host launch overhead disappears.
3. **Fused LoRA projections:** Stack sibling `A` matrices that share the same normalized input (`q_proj`, `k_proj`, `v_proj`, and optionally router) into one GEMM, and fuse `B` additions directly into the target output buffer.
4. **Adaptive `k` and pooled MoE routing:** On memory-bandwidth-bound single-stream (`C=1`) decode, pooling or capping distinct routed experts across draft rows (`M_cap`) trades a small $\tau$ dip for a large MoE byte reduction. Measure the net tok/s tradeoff with interleaved A/B runs.
5. **Pruned draft head (only with `>= 99.5%` coverage):** Only replace the full `lm_head` during drafting with a smaller `K`-row head if `flora vocab` confirms out-of-sample coverage `>= 99.5%` (including EOS/special IDs); lower coverage causes chain truncation that cancels the head speedup.
6. **Multi-stream batching (`C >= 4–8`):** Because Floodgates adds `0 B` of per-stream draft KV and zero verify-side context absorption, it scales cleanly to higher concurrency and long contexts (`50K–100K+`) where standalone drafters incur extra KV bandwidth and memory overhead.

---

## 5. Mandatory Engine Bringup Tests

Before shipping Floodgates in your engine, verify every gate below:

1. **Step-0 zero-init identity:** With all `B` and `out_proj` tensors zeroed, the draft pass matches an unadapted 1-pass forward of the base model bit-for-bit (or within standard BF16 tolerance).
2. **KV & recurrent-state non-mutation:** Snapshot committed KV cache (and any conv/recurrent buffers) before `forward_draft` and assert bit-exact equality afterward.
3. **Rewind correctness:** Force a partial acceptance (`m < k`) and verify that committed states match a clean serial decode through `ctx_len + m`.
4. **End-to-end greedy parity:** Run a multi-domain prompt suite (`temperature = 0`) with drafting OFF vs ON and assert **100% bit-exact token / SHA-256 parity** across every prompt.
5. **Interleaved throughput hygiene:** Benchmark with alternating `control / candidate` pairs after GPU warm-up, reporting both `tok/s`, `draft_ms`, `verify_ms`, `τ`, and `slot-0` acceptance.
