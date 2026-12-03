"""Abstract adapter interface connecting any looped or depth-skip transformer to FLoRa."""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass
from typing import Any

import torch
import torch.nn as nn

from ..config import FLoRaConfig
from ..modules import FLoRaAdapterSet


@dataclass
class ContextState:
    """Read-only frozen prefix state produced by `forward_context`."""

    kv_cache: Any
    ctx_len: int
    last_hidden: torch.Tensor | None = None
    taps: torch.Tensor | None = None


class LoopedModelAdapter(nn.Module, ABC):
    """Contract between a target transformer and FLoRa's trainer/evaluator."""

    @property
    @abstractmethod
    def num_layers(self) -> int:
        """Number of unique physical layers in one shallow draft pass."""

    @property
    @abstractmethod
    def hidden_size(self) -> int:
        """Model hidden dimension H."""

    @property
    @abstractmethod
    def vocab_size(self) -> int:
        """Vocabulary size V."""

    @property
    @abstractmethod
    def mask_token_id(self) -> int:
        """Dedicated mask token ID never emitted by the greedy verifier."""

    @property
    def n_layers_per_attn_res_block(self) -> int:
        """Block-attention-residual period (0 if unused)."""
        return 0

    @property
    def logit_softcap(self) -> float:
        """Target final logit softcap (0.0 if uncapped)."""
        return 0.0

    @abstractmethod
    def layer_specs(self, layer_idx: int) -> dict[str, tuple[int, int]]:
        """Return `(in_features, out_features)` for each adaptable projection on physical `layer_idx`."""

    @abstractmethod
    def embed_tokens(self, ids: torch.Tensor) -> torch.Tensor:
        """Embed token IDs `[..., L]` -> `[..., L, H]`."""

    @abstractmethod
    def unembed(self, hidden: torch.Tensor, keep_ids: torch.Tensor | None = None) -> torch.Tensor:
        """Project draft or context hidden states `[..., H]` -> raw logits `[..., V or K]`."""

    @abstractmethod
    def forward_context(
        self, input_ids: torch.Tensor, compute_logits: bool = False
    ) -> tuple[ContextState, torch.Tensor | None]:
        """Run the frozen base model on committed prefix `input_ids [B, T]`."""

    @abstractmethod
    def forward_draft(
        self,
        anchor_ids: torch.Tensor,
        ctx: ContextState,
        adapters: FLoRaAdapterSet,
        cfg: FLoRaConfig,
        cut_positions: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Run one shallow read-only draft pass without mutating `ctx.kv_cache`.

        Args:
            anchor_ids: `[B, A]` (batched anchors) or `[B]` (single anchor per sequence).
            ctx: frozen prefix state from `forward_context`.
            adapters: `FLoRaAdapterSet` keyed by physical layer index.
            cfg: `FLoRaConfig` specifying `draft_k`, `mask_mode`, and `draft_top_k`.
            cut_positions: optional `[B, A]` or `[B]` indices within `0..ctx.ctx_len-1`.
                For each anchor at cut `c`, context tokens `0..c-1` are visible before the anchor.
        Returns:
            Draft hidden states `[B, A, draft_k, H]` (or `[B, draft_k, H]` if `anchor_ids` is 1D).
        """
