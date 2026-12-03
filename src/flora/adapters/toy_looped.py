"""Fast pure-PyTorch looped transformer reference adapter for testing and quickstarts."""

from __future__ import annotations

import math

import torch
import torch.nn as nn
import torch.nn.functional as F

from ..config import FLoRaConfig
from ..mask import build_draft_mask, to_additive_mask
from ..modules import FLoRaAdapterSet, is_attn_res_boundary
from .base import ContextState, LoopedModelAdapter


class _RMSNorm(nn.Module):
    def __init__(self, dim: int, eps: float = 1e-6) -> None:
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(dim))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        rms = torch.rsqrt(x.float().pow(2).mean(dim=-1, keepdim=True) + self.eps)
        return (x.float() * rms).to(x.dtype) * self.weight.to(x.dtype)


class _ToyLayer(nn.Module):
    def __init__(
        self,
        hidden_size: int,
        num_heads: int,
        num_kv_heads: int,
        mlp_dim: int,
        num_experts: int = 1,
        verify_top_k: int = 1,
    ) -> None:
        super().__init__()
        self.hidden_size = hidden_size
        self.num_heads = num_heads
        self.num_kv_heads = num_kv_heads
        self.head_dim = hidden_size // num_heads
        self.kv_dim = num_kv_heads * self.head_dim
        self.num_experts = num_experts
        self.verify_top_k = min(verify_top_k, max(1, num_experts))

        self.attn_norm = _RMSNorm(hidden_size)
        self.q_proj = nn.Linear(hidden_size, hidden_size, bias=False)
        self.k_proj = nn.Linear(hidden_size, self.kv_dim, bias=False)
        self.v_proj = nn.Linear(hidden_size, self.kv_dim, bias=False)
        self.o_proj = nn.Linear(hidden_size, hidden_size, bias=False)

        self.mlp_norm = _RMSNorm(hidden_size)
        if num_experts > 1:
            self.router = nn.Linear(hidden_size, num_experts, bias=False)
            self.experts_up = nn.ModuleList([nn.Linear(hidden_size, mlp_dim, bias=False) for _ in range(num_experts)])
            self.experts_down = nn.ModuleList([nn.Linear(mlp_dim, hidden_size, bias=False) for _ in range(num_experts)])
        else:
            self.router = None
            self.mlp_up = nn.Linear(hidden_size, mlp_dim, bias=False)
            self.mlp_down = nn.Linear(mlp_dim, hidden_size, bias=False)

    def _expand_kv(self, t: torch.Tensor) -> torch.Tensor:
        # t: [B, kv_heads, L, D] -> [B, num_heads, L, D]
        if self.num_kv_heads == self.num_heads:
            return t
        rep = self.num_heads // self.num_kv_heads
        return t.repeat_interleave(rep, dim=1)

    def forward_ctx(self, x: torch.Tensor) -> tuple[torch.Tensor, tuple[torch.Tensor, torch.Tensor]]:
        bsz, seqlen, _ = x.shape
        h = self.attn_norm(x)
        q = self.q_proj(h).view(bsz, seqlen, self.num_heads, self.head_dim).transpose(1, 2)
        k = self.k_proj(h).view(bsz, seqlen, self.num_kv_heads, self.head_dim).transpose(1, 2)
        v = self.v_proj(h).view(bsz, seqlen, self.num_kv_heads, self.head_dim).transpose(1, 2)

        k_exp = self._expand_kv(k)
        v_exp = self._expand_kv(v)
        scores = torch.matmul(q, k_exp.transpose(-2, -1)) / math.sqrt(self.head_dim)
        causal = torch.triu(torch.full((seqlen, seqlen), float("-inf"), device=x.device, dtype=scores.dtype), diagonal=1)
        attn = torch.softmax(scores + causal, dim=-1)
        out = torch.matmul(attn, v_exp).transpose(1, 2).contiguous().view(bsz, seqlen, self.hidden_size)
        x = x + self.o_proj(out)

        m = self.mlp_norm(x)
        x = x + self._mlp(m, router_lora=None, top_k=self.verify_top_k)
        return x, (k.detach(), v.detach())

    def forward_draft(
        self,
        x: torch.Tensor,
        ctx_kv: tuple[torch.Tensor, torch.Tensor],
        add_mask: torch.Tensor,
        layer_lora: nn.ModuleDict | None,
        draft_top_k: int | None = None,
    ) -> torch.Tensor:
        # x: [B, A, K, H]; ctx_kv: ([B, kv_h, T, D], [B, kv_h, T, D]); add_mask: [B, A, K, T+K]
        bsz, n_anc, dk, _ = x.shape
        h = self.attn_norm(x)

        def proj(base: nn.Linear, key: str, inp: torch.Tensor) -> torch.Tensor:
            y = base(inp)
            if layer_lora is not None and key in layer_lora:
                y = y + layer_lora[key](inp)
            return y

        q = proj(self.q_proj, "q_proj", h).view(bsz, n_anc, dk, self.num_heads, self.head_dim).permute(0, 1, 3, 2, 4)
        kb = proj(self.k_proj, "k_proj", h).view(bsz, n_anc, dk, self.num_kv_heads, self.head_dim).permute(0, 1, 3, 2, 4)
        vb = proj(self.v_proj, "v_proj", h).view(bsz, n_anc, dk, self.num_kv_heads, self.head_dim).permute(0, 1, 3, 2, 4)

        # Read-only view of committed prefix KV (never mutated!)
        k_ctx, v_ctx = ctx_kv
        k_ctx_e = k_ctx[:, None, :, :, :].expand(bsz, n_anc, -1, -1, -1)
        v_ctx_e = v_ctx[:, None, :, :, :].expand(bsz, n_anc, -1, -1, -1)
        k_all = torch.cat([k_ctx_e, kb], dim=3)
        v_all = torch.cat([v_ctx_e, vb], dim=3)

        if self.num_kv_heads != self.num_heads:
            rep = self.num_heads // self.num_kv_heads
            k_all = k_all.repeat_interleave(rep, dim=2)
            v_all = v_all.repeat_interleave(rep, dim=2)

        scores = torch.matmul(q, k_all.transpose(-2, -1)) / math.sqrt(self.head_dim)
        scores = scores + add_mask[:, :, None, :, :].to(dtype=scores.dtype)
        attn = torch.softmax(scores, dim=-1)
        out = torch.matmul(attn, v_all).permute(0, 1, 3, 2, 4).contiguous().view(bsz, n_anc, dk, self.hidden_size)
        x = x + proj(self.o_proj, "o_proj", out)

        m = self.mlp_norm(x)
        r_lora = layer_lora["router"] if (layer_lora is not None and "router" in layer_lora) else None
        tk = self.verify_top_k if draft_top_k is None else min(draft_top_k, max(1, self.num_experts))
        mlp_out = self._mlp(m, router_lora=r_lora, top_k=tk)
        if layer_lora is not None and "mlp_bypass" in layer_lora:
            mlp_out = mlp_out + layer_lora["mlp_bypass"](m)
        return x + mlp_out

    def _mlp(self, m: torch.Tensor, router_lora: nn.Module | None, top_k: int) -> torch.Tensor:
        if self.router is None:
            return self.mlp_down(F.silu(self.mlp_up(m)))
        logits = self.router(m)
        if router_lora is not None:
            logits = logits + router_lora(m)
        vals, idx = torch.topk(logits, k=top_k, dim=-1)
        probs = torch.softmax(vals, dim=-1)
        out = torch.zeros_like(m)
        for e in range(self.num_experts):
            mask_e = (idx == e)
            if not mask_e.any():
                continue
            w = (probs * mask_e.to(probs.dtype)).sum(dim=-1, keepdim=True)
            out = out + w * self.experts_down[e](F.silu(self.experts_up[e](m)))
        return out


class ToyLoopedTransformer(LoopedModelAdapter):
    """Small pure-PyTorch looped transformer with GQA, optional MoE, and block residuals."""

    def __init__(
        self,
        vocab_size: int = 128,
        hidden_size: int = 64,
        n_layers: int = 6,
        core_start: int = 2,
        core_layers: int = 2,
        loop_passes: int = 3,
        num_heads: int = 4,
        num_kv_heads: int = 2,
        mlp_dim: int = 128,
        num_experts: int = 1,
        verify_top_k: int = 1,
        n_layers_per_attn_res_block: int = 0,
        logit_softcap: float = 30.0,
        seed: int = 0,
    ) -> None:
        super().__init__()
        if core_start + core_layers > n_layers:
            raise ValueError("core_start + core_layers must be <= n_layers")
        self._vocab_size = vocab_size
        self._hidden_size = hidden_size
        self._n_layers = n_layers
        self.core_start = core_start
        self.core_layers = core_layers
        self.loop_passes = max(1, loop_passes)
        self._n_layers_per_attn_res_block = n_layers_per_attn_res_block
        self._logit_softcap = float(logit_softcap)

        gen = torch.Generator().manual_seed(seed)
        self.tok_emb = nn.Embedding(vocab_size, hidden_size)
        nn.init.normal_(self.tok_emb.weight, std=0.05, generator=gen)
        self.layers = nn.ModuleList(
            [
                _ToyLayer(hidden_size, num_heads, num_kv_heads, mlp_dim, num_experts, verify_top_k)
                for _ in range(n_layers)
            ]
        )
        self.final_norm = _RMSNorm(hidden_size)
        self.lm_head = nn.Linear(hidden_size, vocab_size, bias=False)
        nn.init.normal_(self.lm_head.weight, std=0.05, generator=gen)
        # Keep mask token logits suppressed so greedy verifier never emits mask_token_id
        with torch.no_grad():
            self.lm_head.weight[self.mask_token_id].zero_()

    @property
    def num_layers(self) -> int:
        return self._n_layers

    @property
    def hidden_size(self) -> int:
        return self._hidden_size

    @property
    def vocab_size(self) -> int:
        return self._vocab_size

    @property
    def mask_token_id(self) -> int:
        return self._vocab_size - 1

    @property
    def n_layers_per_attn_res_block(self) -> int:
        return self._n_layers_per_attn_res_block

    @property
    def logit_softcap(self) -> float:
        return self._logit_softcap

    def layer_specs(self, layer_idx: int) -> dict[str, tuple[int, int]]:
        layer = self.layers[layer_idx]
        specs: dict[str, tuple[int, int]] = {
            "q_proj": (self._hidden_size, self._hidden_size),
            "k_proj": (self._hidden_size, layer.kv_dim),
            "v_proj": (self._hidden_size, layer.kv_dim),
            "o_proj": (self._hidden_size, self._hidden_size),
            "mlp_bypass": (self._hidden_size, self._hidden_size),
        }
        if layer.router is not None:
            specs["router"] = (self._hidden_size, layer.num_experts)
        return specs

    def embed_tokens(self, ids: torch.Tensor) -> torch.Tensor:
        return self.tok_emb(ids)

    def unembed(self, hidden: torch.Tensor, keep_ids: torch.Tensor | None = None) -> torch.Tensor:
        h = self.final_norm(hidden)
        if keep_ids is not None:
            w = self.lm_head.weight.index_select(0, keep_ids.to(device=h.device))
            return F.linear(h, w)
        return self.lm_head(h)

    def _visit_schedule(self) -> list[int]:
        pre = list(range(0, self.core_start))
        core = list(range(self.core_start, self.core_start + self.core_layers))
        coda = list(range(self.core_start + self.core_layers, self._n_layers))
        return pre + (core * self.loop_passes) + coda

    def forward_context(
        self, input_ids: torch.Tensor, compute_logits: bool = False
    ) -> tuple[ContextState, torch.Tensor | None]:
        x = self.embed_tokens(input_ids)
        kv_by_layer: dict[int, tuple[torch.Tensor, torch.Tensor]] = {}
        block_anchor = x
        for layer_idx in self._visit_schedule():
            if is_attn_res_boundary(layer_idx, self._n_layers_per_attn_res_block):
                x = 0.5 * (x + block_anchor)
                block_anchor = x
            x, kv = self.layers[layer_idx].forward_ctx(x)
            kv_by_layer[layer_idx] = kv
        logits = self.unembed(x) if compute_logits else None
        if logits is not None and self._logit_softcap > 0.0:
            logits = self._logit_softcap * torch.tanh(logits / self._logit_softcap)
        ctx = ContextState(kv_cache=kv_by_layer, ctx_len=int(input_ids.shape[1]), last_hidden=x[:, -1, :].detach())
        return ctx, logits

    def forward_draft(
        self,
        anchor_ids: torch.Tensor,
        ctx: ContextState,
        adapters: FLoRaAdapterSet,
        cfg: FLoRaConfig,
        cut_positions: torch.Tensor | None = None,
    ) -> torch.Tensor:
        squeeze_anchor = anchor_ids.ndim == 1
        if squeeze_anchor:
            anchor_ids = anchor_ids[:, None]
        bsz, n_anc = anchor_ids.shape
        dk = cfg.draft_k
        dev = anchor_ids.device

        # Construct [anchor, mask, ..., mask] block
        masks = torch.full((bsz, n_anc, max(0, dk - 1)), self.mask_token_id, device=dev, dtype=torch.long)
        block_ids = torch.cat([anchor_ids[:, :, None], masks], dim=-1) if dk > 1 else anchor_ids[:, :, None]
        x = self.embed_tokens(block_ids)

        # Build per-anchor visibility mask [B, A, dk, ctx_len + dk]
        base_mask = build_draft_mask(ctx.ctx_len, dk, mode=cfg.mask_mode, device=dev, dtype=torch.bool)
        if cut_positions is None:
            full_mask = base_mask[None, None, :, :].expand(bsz, n_anc, dk, ctx.ctx_len + dk)
        else:
            cp = cut_positions[:, None] if cut_positions.ndim == 1 else cut_positions
            ctx_idx = torch.arange(ctx.ctx_len, device=dev)[None, None, None, :]
            # Visible prefix tokens are strictly before the anchor's cut position (< cut)
            ctx_vis = ctx_idx < cp[:, :, None, None]
            draft_vis = base_mask[None, None, :, ctx.ctx_len :].expand(bsz, n_anc, dk, dk)
            full_mask = torch.cat([ctx_vis.expand(bsz, n_anc, dk, ctx.ctx_len), draft_vis], dim=-1)
        add_mask = to_additive_mask(full_mask, dtype=x.dtype)

        active = cfg.lora.active_layers if cfg.lora.active_layers is not None else list(range(self._n_layers))
        block_anchor = x
        for physical_idx in active:
            if is_attn_res_boundary(physical_idx, self._n_layers_per_attn_res_block):
                x = 0.5 * (x + block_anchor)
                block_anchor = x
            x = self.layers[physical_idx].forward_draft(
                x,
                ctx.kv_cache[physical_idx],
                add_mask=add_mask,
                layer_lora=adapters.get_layer(physical_idx),
                draft_top_k=cfg.draft_top_k,
            )
        return x[:, 0, :, :] if squeeze_anchor else x
