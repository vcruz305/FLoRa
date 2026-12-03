# Adding a Model to FLoRa: Writing a `LoopedModelAdapter`

FLoRa does not edit your model. It needs one subclass of `flora.adapters.LoopedModelAdapter` that exposes four things:

1. **Projection shapes** for the LoRA targets (`layer_specs`).
2. **A frozen forward pass** over committed context that returns the KV cache (`forward_context`).
3. **A read-only draft pass** over a block of mask tokens (`forward_draft`).
4. **The unembedding**, with an optional pruned vocabulary (`unembed`).

Everything else, including LoRA, the Markov head, masks, losses, rollouts, eval, and export, lives in FLoRa.

Two references ship with the package:

- `flora.adapters.toy_looped.ToyLoopedTransformer`: a small pure-PyTorch looped transformer with GQA attention, a KV cache, optional attention-residual blocks, and optional MoE. Read this first. It is the executable specification for every rule below.
- `flora.adapters.hf_generic.HFLoopedAdapter`: a generic wrapper for Hugging Face causal LMs with layer-skip or looped `model.layers` stacks, plus extension hooks for custom architectures.

---

## Step 1: Map the architecture

Read the model config and write these down before coding. The planner uses the same numbers, so put them in a `ModelSpec` JSON too (see `examples/configs/`).

| Quantity | Where it comes from | Used by |
|---|---|---|
| `num_layers` | Physical layers in one shallow pass (the unique parameter sets) | every layer loop, `draft_layers` default |
| `loop_core_layers`, `loop_passes` | Which layers repeat and how many times the verifier runs them | planner visit counts |
| `n_layers_per_attn_res_block` | Period of attention-residual blocks, or `0` | `is_attn_res_boundary` |
| `hidden_size`, `vocab_size` | Model dimensions | LoRA shapes, Markov head |
| `mask_token_id` | A token the verifier never emits (a reserved or unused ID) | mask block input |
| `logit_softcap` | The verifier's final-logit softcap, or `0.0` | `unembed`, identically for teacher and student |
| Per-layer projections | Attention `q/k/v/o`, MLP bypass, router (MoE only) | `layer_specs` |

`mask_token_id` must not be a token the greedy verifier produces, or the mask block gets confused with real output.

---

## Step 2: `layer_specs(layer_idx)`

Return `(in_features, out_features)` for each adapted projection on that physical layer. Keys are fixed strings:

- `"q_proj"`, `"k_proj"`, `"v_proj"`, `"o_proj"`: attention projections. Under GQA, the `k` and `v` out features are `kv_heads × head_dim`.
- `"mlp_bypass"`: a LoRA beside the MLP output path, using the MLP's input and output width.
- `"router"`: optional, MoE layers only, sized `(hidden_size, num_experts)`.

The shapes must equal the base linear layers exactly, or the LoRA delta cannot add to the base output.

---

## Step 3: `forward_context(input_ids, compute_logits=False)`

Run the frozen base model over the committed prefix. Return `(ContextState, logits_or_None)`:

- `kv_cache`: whatever your attention uses for keys and values, kept as-is.
- `ctx_len`: committed length.
- `last_hidden`: final hidden state at the last position, optional.
- `taps`: optional intermediate states, not required by the default path.

This call never changes weights. The trainer runs it under `torch.no_grad()`.

---

## Step 4: `forward_draft(anchor_ids, ctx, adapters, cfg, cut_positions=None)`

This is the core of FLoRa. Follow these rules in order:

1. **Build the mask.** `build_draft_mask(ctx.ctx_len, cfg.draft_k, cfg.mask_mode)` returns a boolean `[draft_k, ctx_len + draft_k]` mask, `True` meaning *may attend*. Convert with `to_additive_mask` if your attention takes additive masks. The default is `"slot0_clean_bidir"` (see LESSONS §3).
2. **Build the block input.** Position 0 holds the anchor token's embedding (row 0 predicts slot 0). Positions `1..draft_k-1` hold `embed_tokens(mask_token_id)`.
3. **Run one shallow pass.** Iterate the physical layers `0..num_layers-1` once. For a looped model, this is the whole stack once, not the loop.
4. **Read the cache, never write it.** Keys and values for context come from read-only slices or views of `ctx.kv_cache`. Keys and values for the block are computed locally and never appended to the cache. Do not call any cache `update`/`append`.
5. **Apply LoRA by physical index.** Every per-layer adapter is keyed by the physical layer index. Never key by the position in an active subset.
6. **Apply residual boundaries by physical index.** `is_attn_res_boundary(physical_layer_idx, n_layers_per_attn_res_block)`, never `idx % n` on an active-subset index (LESSONS §6).
7. **Return the hidden states** for each block row, shaped `[B, A, draft_k, H]` (or `[B, draft_k, H]` for one anchor per sequence).

`cut_positions` tells the trainer where each anchor sits inside the prefix. Honor it in the attention mask when sampling several anchors per sequence.

---

## Step 5: `unembed(hidden, keep_ids=None)`

Apply the same final norm and LM head as the verifier. With `keep_ids`, use only those vocabulary rows (the pruned head from `flora vocab`). Apply `logit_softcap` identically on every path that scores draft logits, teacher and student alike (LESSONS §5). Pruned `keep_ids` must include the EOS and special IDs (LESSONS §7).

---

## Skeleton

```python
import torch
from flora import ContextState, FLoRaAdapterSet, FLoRaConfig, LoopedModelAdapter
from flora.mask import build_draft_mask, to_additive_mask
from flora.modules import is_attn_res_boundary


class MyLoopedAdapter(LoopedModelAdapter):
    def __init__(self, base_model, mask_token_id: int) -> None:
        super().__init__()
        self.base = base_model
        self._mask_token_id = mask_token_id

    @property
    def num_layers(self) -> int:
        return len(self.base.layers)

    @property
    def hidden_size(self) -> int:
        return self.base.config.hidden_size

    @property
    def vocab_size(self) -> int:
        return self.base.config.vocab_size

    @property
    def mask_token_id(self) -> int:
        return self._mask_token_id

    def layer_specs(self, layer_idx: int) -> dict[str, tuple[int, int]]:
        attn = self.base.layers[layer_idx].self_attn
        return {
            "q_proj": (attn.q_proj.in_features, attn.q_proj.out_features),
            "k_proj": (attn.k_proj.in_features, attn.k_proj.out_features),
            "v_proj": (attn.v_proj.in_features, attn.v_proj.out_features),
            "o_proj": (attn.o_proj.in_features, attn.o_proj.out_features),
            "mlp_bypass": (self.hidden_size, self.hidden_size),
        }

    def embed_tokens(self, ids: torch.Tensor) -> torch.Tensor:
        return self.base.embed_tokens(ids)

    def unembed(self, hidden: torch.Tensor, keep_ids: torch.Tensor | None = None) -> torch.Tensor:
        h = self.base.final_norm(hidden)
        if keep_ids is not None:
            return torch.nn.functional.linear(h, self.base.lm_head.weight.index_select(0, keep_ids))
        return self.base.lm_head(h)

    def forward_context(self, input_ids: torch.Tensor, compute_logits: bool = False):
        kv_by_layer, last_h, logits = self.base.run_full_looped_pass(input_ids, compute_logits=compute_logits)
        return ContextState(kv_cache=kv_by_layer, ctx_len=int(input_ids.shape[1]), last_hidden=last_h), logits

    def forward_draft(self, anchor_ids, ctx, adapters: FLoRaAdapterSet, cfg: FLoRaConfig, cut_positions=None):
        mask = to_additive_mask(build_draft_mask(ctx.ctx_len, cfg.draft_k, mode=cfg.mask_mode, device=anchor_ids.device))
        # Build [anchor, mask, ..., mask], iterate physical layer indices once,
        # read ctx.kv_cache[physical_idx] read-only (never mutate), apply adapters.get_layer(physical_idx),
        # and use is_attn_res_boundary(physical_idx, self.n_layers_per_attn_res_block).
        ...
```

---

## Validation checklist

Run these before trusting an adapter:

1. **Shapes.** Each `layer_specs` entry equals the base projection's `(in, out)`.
2. **Read-only cache.** Clone every tensor in `ctx.kv_cache`, call `forward_draft`, then assert `torch.equal` for each. The cache must be bit-identical.
3. **Step-0 identity.** With freshly initialized adapters, draft hidden states equal the base-only draft. This follows from zero-init `B` and `out_proj`.
4. **Boundary indices.** Check `is_attn_res_boundary` with an active subset and confirm the boundary lands on the physical layer.
5. **Greedy τ.** `evaluate_greedy_tau` at step 0 must match the untrained baseline.
6. **Planner.** Your `ModelSpec` runs through `flora plan` without a warning you did not expect.

## Common mistakes

- Keying LoRA or boundaries by active-subset index.
- Mutating the KV cache inside `forward_draft`. Verification for the next cycle then reads corrupted context.
- Mismatched softcaps between teacher and student, or between training and eval.
- A `mask_token_id` that the verifier can emit.
- Pruned `keep_ids` missing EOS or special IDs.
- Using `draft_layers < num_layers` on a looped model (LESSONS §2).
