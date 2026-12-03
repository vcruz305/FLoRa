"""Attention masks for Floodgates self-speculative drafting."""

from __future__ import annotations

import torch


def build_draft_mask(
    ctx_len: int,
    draft_k: int,
    mode: str = "slot0_clean_bidir",
    device: torch.device | str | None = None,
    dtype: torch.dtype = torch.bool,
) -> torch.Tensor:
    """Build a [draft_k, ctx_len + draft_k] attention mask (True = allowed to attend).

    All draft rows attend to every committed prefix token [0 .. ctx_len - 1].
    Within the draft block [ctx_len .. ctx_len + draft_k - 1]:
      - "slot0_clean_bidir": row 0 (anchor predicting slot 0) attends ONLY to prefix
        tokens and itself (never future mask slots 1..draft_k-1); rows 1..draft_k-1
        attend bidirectionally across the entire draft block.
      - "full_bidir": all draft rows attend to all draft columns.
      - "causal": draft row i attends to draft columns 0..i.
    """
    if ctx_len < 0:
        raise ValueError(f"ctx_len must be >= 0, got {ctx_len}")
    if draft_k < 1:
        raise ValueError(f"draft_k must be >= 1, got {draft_k}")

    total_len = ctx_len + draft_k
    mask = torch.zeros((draft_k, total_len), device=device, dtype=torch.bool)
    if ctx_len > 0:
        mask[:, :ctx_len] = True

    if mode == "slot0_clean_bidir":
        mask[0, ctx_len] = True
        if draft_k > 1:
            mask[1:, ctx_len:] = True
    elif mode == "full_bidir":
        mask[:, ctx_len:] = True
    elif mode == "causal":
        tril = torch.tril(torch.ones((draft_k, draft_k), device=device, dtype=torch.bool))
        mask[:, ctx_len:] = tril
    else:
        raise ValueError(
            f"Unsupported mask mode {mode!r}; expected 'slot0_clean_bidir', 'full_bidir', or 'causal'"
        )

    return mask if dtype == torch.bool else mask.to(dtype=dtype)


def to_additive_mask(bool_mask: torch.Tensor, dtype: torch.dtype = torch.float32) -> torch.Tensor:
    """Convert a boolean attention mask (True = attend) into additive 0.0 / -inf scores."""
    if bool_mask.dtype != torch.bool:
        bool_mask = bool_mask.bool()
    out = torch.zeros(bool_mask.shape, device=bool_mask.device, dtype=dtype)
    return out.masked_fill(~bool_mask, float("-inf"))
