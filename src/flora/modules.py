"""Core Floodgates LoRA adapters, factored Markov head, and boundary guards."""

from __future__ import annotations

import math
from typing import Mapping

import torch
import torch.nn as nn
import torch.nn.functional as F

from .config import FLoRaConfig


def is_attn_res_boundary(physical_layer_idx: int, n_layers_per_block: int) -> bool:
    """Return True iff physical_layer_idx starts a new block-attention-residual group.

    ALWAYS pass the physical layer index in the full base stack, NEVER an index into
    a layer-skipped / active-layer subset.
    """
    if physical_layer_idx < 0:
        raise ValueError(f"physical_layer_idx must be >= 0, got {physical_layer_idx}")
    if n_layers_per_block <= 0:
        return False
    return physical_layer_idx > 0 and (physical_layer_idx % n_layers_per_block == 0)


class LowRankAdapter(nn.Module):
    """Zero-initialized low-rank adapter delta: scale * ((dropout(x) @ A.T) @ B.T)."""

    def __init__(
        self,
        in_features: int,
        out_features: int,
        rank: int,
        alpha: float | None = None,
        dropout: float = 0.0,
    ) -> None:
        super().__init__()
        if rank <= 0:
            raise ValueError(f"rank must be > 0, got {rank}")
        self.in_features = in_features
        self.out_features = out_features
        self.rank = rank
        self.alpha = float(rank) if alpha is None else float(alpha)
        self.scale = self.alpha / float(rank)
        self.dropout = nn.Dropout(dropout) if dropout > 0.0 else nn.Identity()

        self.A = nn.Parameter(torch.empty(rank, in_features))
        self.B = nn.Parameter(torch.zeros(out_features, rank))
        nn.init.kaiming_uniform_(self.A, a=math.sqrt(5))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = F.linear(self.dropout(x), self.A.to(dtype=x.dtype))
        out = F.linear(h, self.B.to(dtype=x.dtype))
        return out * self.scale


class FactoredMarkovHead(nn.Module):
    """Low-rank next-token bigram logit correction with configurable softcapping.

    Zero-initialized `out_proj` guarantees step-0 bias is identically 0.0.
    """

    def __init__(
        self,
        vocab_size: int,
        hidden_size: int,
        rank: int = 128,
        softcap: float = 30.0,
        softcap_mode: str = "after_correction",
    ) -> None:
        super().__init__()
        valid = {"after_correction", "before_correction", "none"}
        if softcap_mode not in valid:
            raise ValueError(f"softcap_mode must be one of {sorted(valid)}, got {softcap_mode!r}")
        self.vocab_size = vocab_size
        self.hidden_size = hidden_size
        self.rank = rank
        self.softcap = float(softcap)
        self.softcap_mode = softcap_mode

        self.prev_embed = nn.Embedding(vocab_size, rank)
        nn.init.normal_(self.prev_embed.weight, mean=0.0, std=0.02)
        self.hidden_proj = nn.Linear(hidden_size, rank, bias=False)
        nn.init.normal_(self.hidden_proj.weight, mean=0.0, std=1.0 / math.sqrt(hidden_size))
        self.out_proj = nn.Parameter(torch.zeros(vocab_size, rank))

    def apply_softcap(self, x: torch.Tensor) -> torch.Tensor:
        if self.softcap > 0.0:
            return self.softcap * torch.tanh(x / self.softcap)
        return x

    def forward(
        self,
        raw_logits: torch.Tensor,
        h_draft: torch.Tensor,
        prev_token_ids: torch.Tensor,
        candidate_ids: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Apply factored Markov bias to raw_logits.

        Args:
            raw_logits: [..., V] (if candidate_ids is None) or [..., C] (if candidate_ids is provided).
            h_draft: [..., H] draft hidden state for each slot.
            prev_token_ids: [...] previous token IDs (anchor for slot 0, drafted[j-1] for slot j).
            candidate_ids: optional [..., C] global vocab IDs for fast candidate-only scoring.
        """
        h_f = h_draft.float()
        gate = F.linear(h_f, self.hidden_proj.weight.float()) * self.prev_embed(prev_token_ids).float()
        if candidate_ids is not None:
            cand_w = F.embedding(candidate_ids, self.out_proj.float())  # [..., C, rank]
            bias = torch.einsum("...cr,...r->...c", cand_w, gate)
        else:
            bias = F.linear(gate, self.out_proj.float())

        raw_f = raw_logits.float()
        if self.softcap_mode == "after_correction":
            return self.apply_softcap(raw_f + bias)
        if self.softcap_mode == "before_correction":
            return self.apply_softcap(raw_f) + bias
        return raw_f + bias


class FLoRaAdapterSet(nn.Module):
    """Collection of per-layer Floodgates LoRA adapters and optional Markov head."""

    def __init__(
        self,
        layer_specs_by_idx: Mapping[int, Mapping[str, tuple[int, int]]],
        hidden_size: int,
        vocab_size: int,
        cfg: FLoRaConfig,
    ) -> None:
        super().__init__()
        self.cfg = cfg
        self.hidden_size = hidden_size
        self.vocab_size = vocab_size
        self.layers = nn.ModuleDict()

        active = set(cfg.lora.active_layers) if cfg.lora.active_layers is not None else None
        for layer_idx in sorted(layer_specs_by_idx.keys()):
            if active is not None and layer_idx not in active:
                continue
            specs = layer_specs_by_idx[layer_idx]
            proj_dict = nn.ModuleDict()
            for proj_name in cfg.lora.target_modules:
                if proj_name in specs:
                    in_f, out_f = specs[proj_name]
                    proj_dict[proj_name] = LowRankAdapter(
                        in_f, out_f, rank=cfg.lora.rank, alpha=cfg.lora.alpha, dropout=cfg.lora.dropout
                    )
            if cfg.lora.mlp_bypass_rank > 0 and "mlp_bypass" in specs:
                in_f, out_f = specs["mlp_bypass"]
                proj_dict["mlp_bypass"] = LowRankAdapter(
                    in_f, out_f, rank=cfg.lora.mlp_bypass_rank, alpha=float(cfg.lora.mlp_bypass_rank),
                    dropout=cfg.lora.dropout,
                )
            if cfg.lora.router_lora_rank > 0 and "router" in specs:
                in_f, out_f = specs["router"]
                proj_dict["router"] = LowRankAdapter(
                    in_f, out_f, rank=cfg.lora.router_lora_rank, alpha=float(cfg.lora.router_lora_rank),
                    dropout=cfg.lora.dropout,
                )
            self.layers[str(layer_idx)] = proj_dict

        self.markov: FactoredMarkovHead | None = None
        if cfg.markov.enabled:
            self.markov = FactoredMarkovHead(
                vocab_size=vocab_size,
                hidden_size=hidden_size,
                rank=cfg.markov.rank,
                softcap=cfg.markov.softcap,
                softcap_mode=cfg.markov.softcap_mode,
            )

    def get_layer(self, physical_layer_idx: int) -> nn.ModuleDict | None:
        key = str(physical_layer_idx)
        return self.layers[key] if key in self.layers else None

    def parameter_count(self) -> dict[str, int]:
        lora_n = sum(p.numel() for p in self.layers.parameters())
        markov_n = sum(p.numel() for p in self.markov.parameters()) if self.markov is not None else 0
        return {"lora": lora_n, "markov": markov_n, "total": lora_n + markov_n}

    def export_state_dict(self, dtype: torch.dtype = torch.bfloat16) -> dict[str, torch.Tensor]:
        return {
            k: v.detach().to(device="cpu", dtype=dtype).contiguous()
            for k, v in self.state_dict().items()
        }

    def load_state_dict_strict(self, state_dict: Mapping[str, torch.Tensor]) -> None:
        self.load_state_dict(state_dict, strict=True)
