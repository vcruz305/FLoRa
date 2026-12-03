# Inkling-2-Mini Floodgates Benchmarks

End-to-end training and serving results for Floodgates (`arXiv:2611.33896`) on [`thinkingmachines/Inkling-2-Mini`](https://huggingface.co/thinkingmachines/Inkling-2-Mini) — a 24-unique-layer looped MoE transformer (`6` prelude + `12` core looped `3×` + `6` coda = `48` logical layer visits, `128` experts, `top-8` verify routing, `hidden_size = 2304`, `vocab_size = 201,088`).

- **Pretrained adapter:** [`vcruz305/inkling2-mini-floodgates`](https://huggingface.co/vcruz305/inkling2-mini-floodgates) (`v4_champ_24L_top4_k12/floodgates.safetensors`, 200 MB BF16 sidecar)
- **Trainer, roofline planner & CLI:** [`vcruz305/FLoRa`](https://github.com/vcruz305/FLoRa)

---

## 1. Adapter Configuration (`V4-Champ`)

| Parameter | Value |
|---|---|
| Adapter file | `v4_champ_24L_top4_k12/floodgates.safetensors` (`200 MB` BF16) |
| Active draft layers | All `24` unique physical layers (1 shallow pass vs 48 verify visits) |
| Draft attention mask | `slot0_clean_bidir` (`k = 12` trained; `k = 7` / `k = 12` evaluated) |
| Draft MoE routing | `draft_topk = 4` (vs `top-8` target verify) |
| Markov head | Factored rank `128`, softcap `30.0`, `after_correction` |
| Training data | `8,704` greedy target self-rollouts (`~3.4M` tokens across GSM8K, MATH, code, prose) |
| Training schedule | `6,000` steps, pure prefix-weighted CE (`kl_weight = 0.0`), ~2 hours on 1× B200 |
| Extra draft KV cache | **`0 B`** (reads target prefix KV cache in place) |

---

## 2. Offline Greedy Acceptance (`val_128_v2`, 128 sequences / 51,278 tokens)

Measured with exact greedy speculative decoding cycle simulation (`pos += accepted + 1`) against the frozen BF16 target:

| Drafter | `k` | Overall $\tau$ | GSM8K | MATH | Code | Prose | Slot-0 |
|---|---:|---:|---:|---:|---:|---:|---:|
| **Floodgates `V4-Champ` (`24L`, `top-4`)** | **12** | **`4.616`** | **`5.917`** | **`5.628`** | **`4.453`** | **`3.607`** | `87.7%` |
| **Floodgates `V4-Champ` (`24L`, `top-4`)** | **7** | **`4.309`** | `5.174` | `5.085` | `4.253` | `3.471` | **`88.4%`** |
| DSpark (`mtp.safetensors`, 3L dense + Markov-256) | 7 | `3.162` | `3.778` | `3.549` | `3.480` | `2.424` | `70.7%` |

- Floodgates beats DSpark's $\tau$ by **`+36.3%` at `k=7`** and **`+46.0%` at `k=12`**.
- **B200 PyTorch E2E (`k=12`, `top-4`):** **`3.26×`** speedup vs 1-token serial BF16 (`24.05` vs `7.39 tok/s`, 16 prompts); batched scaling (`B = 1, 4, 8, 16`) holds **`2.46×–2.67×`** across 4 domains and **`2.95×–3.42×`** on GSM8K (`310.6` vs `116.4 tok/s` at `B = 16`).

---

## 3. Serving Head-to-Head (Stealth Engine): RTX PRO 6000 600W (`96 GB`, `1.8 TB/s`, `262K` ctx)

All three drafters were tested in our **stealth inference engine (still in development)** against the same 4-bit quantized `Inkling-2-Mini` target with **`8/8` bit-exact greedy SHA-256 output parity** across 8 multi-domain prompts (`256` output tokens each):

| Metric | Floodgates `V4-Champ` | DSpark (`mtp.safetensors`) | DFlash2 (5L standalone) | Winner |
|---|---:|---:|---:|---|
| **C=1 pooled decode** | `328.44 tok/s` | `319.94 tok/s` | **`430.21 tok/s`** | DFlash2 *(Floodgates beats DSpark `+2.7%`)* |
| **C=1 acceptance $\tau$ (`k=7`)** | **`4.677`** | `3.260` | `4.553` | **Floodgates** |
| **C=1 slot-0 accuracy** | **`90.7%`** | `74.6%` | `~86%` | **Floodgates** |
| **C=1 draft / verify ms** | `4.92 / 9.54 ms` | `0.92 / 9.32 ms` | `1.00 / 9.67 ms` | DSpark / DFlash2 |
| **C=1 by domain (GSM8K / MATH / Code / Prose)** | `376.4 / 382.7 / 327.3 / 260.9` | `342.9 / 375.0 / 341.1 / 252.1` | `471.8 / 535.8 / 441.7 / 330.4` | DFlash2 |
| **C=2 aggregate decode** | `333.76 tok/s` | `399.29 tok/s` | **`503.05 tok/s`** | DFlash2 |
| **C=4 aggregate decode** | `409.63 tok/s` | `406.29 tok/s` | **`507.77 tok/s`** | DFlash2 |
| **C=8 aggregate decode** | **`591.28 tok/s`** | `588.84 tok/s` | `503.39 tok/s` | **Floodgates (`+17.5%` vs DFlash2)** |
| **Prefill 50K / 100K tok/s** | **`18,645.7 / 16,032.2`** | `18,189.9 / 15,752.8` | `18,563.1 / 15,916.6` | **Floodgates** |
| **Peak VRAM (`262K` ctx)** | **`82,007 MiB`** | `85,085 MiB` | `83,211 MiB` | **Floodgates (`0 B` draft KV)** |

---

## 4. Serving Head-to-Head (Stealth Engine): GB10 (`128 GB` unified, `273 GB/s`)

Tested in our **stealth inference engine (still in development)** against the same 4-bit quantized `Inkling-2-Mini` target, 8 prompts × 256 tokens, **`8/8` bit-exact greedy SHA-256 parity** across every arm:

| Arm | C=1 tok/s | $\tau$ | Slot-0 | Draft ms | Verify ms |
|---|---:|---:|---:|---:|---:|
| **DFlash2 (4-bit quantized, 5L standalone)** | **`108.31`** | `4.319` | `85.4%` | `3.14` | `37.44` |
| DFlash2 (BF16, 5L standalone) | `104.32` | `4.356` | `84.8%` | `5.44` | `37.06` |
| **Floodgates `V4-Champ` + 32K FP8 head + pooled routing** | **`92.58`** | `4.317` | `90.3%` | `10.09` | `37.40` |
| Floodgates `V4-Champ` + 32K FP8 head | `91.31` | `4.317` | `89.7%` | `11.41` | `36.75` |
| Floodgates `V4-Champ` + 32K BF16 head | `90.49` | `4.345` | `90.1%` | `11.81` | `37.07` |
| Floodgates `V4-Champ` full 201K head | `90.39` | **`4.421`** | **`92.1%`** | `13.02` | `36.85` |
| DSpark (`mtp.safetensors`) | `80.66–85.99` | `3.058` | `71.5%` | `3.71` | `32.30` |

**Why Floodgates trails DFlash2 at `C=1` on GB10 (and why `flora plan` flags it upfront):**
- On a `273 GB/s` bus, the 4-bit quantized 5-layer DFlash2 drafter is already **92.2% verify-bound** (`37.4 ms` verify + `3.14 ms` 5-layer draft).
- `Inkling-2-Mini` loops only `12` of its `24` unique layers `3×` (`48` logical visits vs `24` unique draft layers), so a 24-layer shared-weight MoE draft streams `4–6×` more bytes per round than a 5-layer `~420 MB` standalone drafter (`10.1–13.0 ms` vs `3.14 ms`), even after cutting the 201K unembed (`~1.5 ms`) down to a 32K FP8 head (`~0.34 ms`, `4.4×` faster).
- Running `flora plan --model-config examples/configs/looped_3x_moe_30b.json --hardware unified-273gbs` predicts this exact outcome (`verify = 36.4 ms`, `draft = 15.1 ms`, `C=1 = NO-GO`, `batched = GO`) before spending a single GPU hour.

---

## 5. Negative Results (What We Tried and Killed)

Published openly so others don't repeat the same dead ends:

1. **Shallow layer stripping on looped models fails:** Stripping 24L down to `6L` LoRA + anchor taps (`τ = 2.92`), `8L` (`τ = 3.17`), `12L` (`τ = 2.94`), or a brand-new `6L` full-rank `393M`-param dense coda drafter (`C3`, `τ = 2.79` with KL / `2.45` pure CE) all collapsed because layer-0 embeddings do not match the latent space of deep-loop pass-2 coda KV caches.
2. **Pruned 32K candidate head on DFlash2 (`C=1`):** Over 3 interleaved pairs on GB10 (`8/8` parity), swapping DFlash2's 201K unembed for a 32K FP8 pruned head cut draft latency by `-38%` (`3.17 → 1.97 ms`), but `0.83%` out-of-sample token misses (`99.17%` coverage) truncated ~5% of rounds (`τ: 4.347 → 4.159`), netting **`-0.62%`** (`106.74` vs `107.41 tok/s`). A valid 199,936-ID identity set (including EOS tokens) matched control identically (`τ = 4.338–4.356`), isolating vocabulary misses as the sole cause.
3. **Small-corpus fine-tuning of an already-converged 5L standalone drafter:** Warm-starting from `incoai/Inkling-2-Mini-DFlash2` on `3.4M` rollout tokens (both `0.5 CE + 0.5 KL` and pure CE + serving-matched top-16 selector CE, `lr = 5e-5` / `3e-5` / `1e-5`) plateaued at **`+0.035 τ`** (`4.261 → 4.296`).
4. **Raising `k` from `7 → 12` on a 273 GB/s MoE:** Increasing verify rows from `8` to `13` activates ~`+9.5` extra unique experts per layer visit across 48 visits, pushing verify cost up enough to require `+1.5` extra accepted tokens from slots `8–12` just to break even (vs `V4-Champ`'s measured `+0.31` offline gain from `k=7 → 12`).

See [`docs/LESSONS.md`](LESSONS.md) for the generalizable engineering rules distilled from these runs.
