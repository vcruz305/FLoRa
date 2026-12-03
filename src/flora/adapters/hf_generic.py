"""Generic Hugging Face CausalLM adapter for looped and depth-skip transformers."""

from __future__ import annotations

from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F

from ..config import FLoRaConfig
from ..mask import build_draft_mask, to_additive_mask
from ..modules import FLoRaAdapterSet, is_attn_res_boundary
from .base import ContextState, LoopedModelAdapter


class HFLoopedAdapter(LoopedModelAdapter):
    """Adapter wrapping a Hugging Face `AutoModelForCausalLM` with `model.layers`.

    Supports both standard depth-skip transformers (drafting over a subset of layers)
    and looped models where `forward_context` populates per-layer KV caches.
    Subclass and override `_layer_draft_forward` for models with custom attention or MoE blocks.
    """

    def __init__(
        self,
        hf_model: nn.Module,
        mask_token_id: int | None = None,
        n_layers_per_attn_res_block: int = 0,
        logit_softcap: float = 0.0,
    ) -> None:
        super().__init__()
        self.hf_model = hf_model
        cfg = hf_model.config
        self._num_layers = int(getattr(cfg, "num_hidden_layers"))
        self._hidden_size = int(getattr(cfg, "hidden_size"))
        self._vocab_size = int(getattr(cfg, "vocab_size"))
        self._mask_token_id = (
            int(mask_token_id)
            if mask_token_id is not None
            else int(getattr(cfg, "mask_token_id", None) or getattr(cfg, "pad_token_id", None) or (self._vocab_size - 1))
        )
        self._n_layers_per_attn_res_block = int(n_layers_per_attn_res_block)
        self._logit_softcap = float(logit_softcap or getattr(cfg, "final_logit_softcapping", 0.0) or 0.0)

        self._backbone = getattr(hf_model, "model", hf_model)
        self._layers = getattr(self._backbone, "layers")
        self._embed = hf_model.get_input_embeddings()
        self._lm_head = hf_model.get_output_embeddings()

    @classmethod
    def from_pretrained(
        cls,
        model_id: str,
        dtype: torch.dtype = torch.bfloat16,
        device_map: str | None = "auto",
        **kwargs: Any,
    ) -> "HFLoopedAdapter":
        try:
            from transformers import AutoModelForCausalLM
        except ImportError as exc:
            raise ImportError(
                "HFLoopedAdapter.from_pretrained requires optional dependencies: pip install 'flora-spec[hf]'"
            ) from exc
        model = AutoModelForCausalLM.from_pretrained(model_id, torch_dtype=dtype, device_map=device_map)
        model.eval()
        return cls(model, **kwargs)

    @property
    def num_layers(self) -> int:
        return self._num_layers

    @property
    def hidden_size(self) -> int:
        return self._hidden_size

    @property
    def vocab_size(self) -> int:
        return self._vocab_size

    @property
    def mask_token_id(self) -> int:
        return self._mask_token_id

    @property
    def n_layers_per_attn_res_block(self) -> int:
        return self._n_layers_per_attn_res_block

    @property
    def logit_softcap(self) -> float:
        return self._logit_softcap

    def layer_specs(self, layer_idx: int) -> dict[str, tuple[int, int]]:
        layer = self._layers[layer_idx]
        attn = getattr(layer, "self_attn", None)
        specs: dict[str, tuple[int, int]] = {"mlp_bypass": (self._hidden_size, self._hidden_size)}
        if attn is not None:
            for name in ("q_proj", "k_proj", "v_proj", "o_proj"):
                mod = getattr(attn, name, None)
                if mod is not None and hasattr(mod, "in_features") and hasattr(mod, "out_features"):
                    specs[name] = (int(mod.in_features), int(mod.out_features))
        mlp = getattr(layer, "mlp", None)
        gate = getattr(mlp, "gate", None) if mlp is not None else None
        if gate is not None and hasattr(gate, "in_features") and hasattr(gate, "out_features"):
            specs["router"] = (int(gate.in_features), int(gate.out_features))
        return specs

    def embed_tokens(self, ids: torch.Tensor) -> torch.Tensor:
        return self._embed(ids)

    def unembed(self, hidden: torch.Tensor, keep_ids: torch.Tensor | None = None) -> torch.Tensor:
        norm = getattr(self._backbone, "norm", None)
        h = norm(hidden) if norm is not None else hidden
        if keep_ids is not None:
            w = self._lm_head.weight.index_select(0, keep_ids.to(device=h.device))
            return F.linear(h, w)
        return self._lm_head(h)

    def forward_context(
        self, input_ids: torch.Tensor, compute_logits: bool = False
    ) -> tuple[ContextState, torch.Tensor | None]:
        out = self.hf_model(
            input_ids=input_ids,
            use_cache=True,
            output_hidden_states=True,
            return_dict=True,
        )
        pkv = out.past_key_values
        # Snapshot read-only KV tensors per physical layer so drafting never mutates HF DynamicCache
        kv_snap: dict[int, tuple[torch.Tensor, torch.Tensor]] = {}
        for idx in range(self._num_layers):
            if hasattr(pkv, "key_cache") and hasattr(pkv, "value_cache"):
                kv_snap[idx] = (pkv.key_cache[idx].detach(), pkv.value_cache[idx].detach())
            else:
                k, v = pkv[idx]
                kv_snap[idx] = (k.detach(), v.detach())
        last_h = out.hidden_states[-1][:, -1, :].detach() if out.hidden_states else None
        logits = out.logits if compute_logits else None
        return ContextState(kv_cache=kv_snap, ctx_len=int(input_ids.shape[1]), last_hidden=last_h), logits

    def forward_draft(
        self,
        anchor_ids: torch.Tensor,
        ctx: ContextState,
        adapters: FLoRaAdapterSet,
        cfg: FLoRaConfig,
        cut_positions: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Generic draft pass attaching temporary LoRA hooks without mutating `ctx.kv_cache`.

        For architectures with custom KV or RoPE APIs, override this method in a model-specific subclass.
        """
        squeeze_anchor = anchor_ids.ndim == 1
        if squeeze_anchor:
            anchor_ids = anchor_ids[:, None]
        bsz, n_anc = anchor_ids.shape
        dk = cfg.draft_k
        dev = anchor_ids.device

        masks = torch.full((bsz, n_anc, max(0, dk - 1)), self.mask_token_id, device=dev, dtype=torch.long)
        block_ids = torch.cat([anchor_ids[:, :, None], masks], dim=-1) if dk > 1 else anchor_ids[:, :, None]
        x = self.embed_tokens(block_ids).view(bsz * n_anc, dk, self._hidden_size)

        base_mask = build_draft_mask(ctx.ctx_len, dk, mode=cfg.mask_mode, device=dev, dtype=torch.bool)
        add_mask = to_additive_mask(base_mask, dtype=x.dtype)[None, None, :, :].expand(bsz * n_anc, 1, dk, ctx.ctx_len + dk)

        active = cfg.lora.active_layers if cfg.lora.active_layers is not None else list(range(self._num_layers))
        block_anchor = x
        for physical_idx in active:
            if is_attn_res_boundary(physical_idx, self._n_layers_per_attn_res_block):
                x = 0.5 * (x + block_anchor)
                block_anchor = x
            x = self._run_hf_layer_readonly(
                physical_idx, x, ctx.kv_cache[physical_idx], add_mask, adapters.get_layer(physical_idx), n_anc
            )
        x = x.view(bsz, n_anc, dk, self._hidden_size)
        return x[:, 0, :, :] if squeeze_anchor else x

    def _run_hf_layer_readonly(
        self,
        physical_idx: int,
        x: torch.Tensor,
        ctx_kv: tuple[torch.Tensor, torch.Tensor],
        add_mask: torch.Tensor,
        layer_lora: nn.ModuleDict | None,
        n_anc: int,
    ) -> torch.Tensor:
        layer = self._layers[physical_idx]
        attn = layer.self_attn
        k_ctx, v_ctx = ctx_kv
        k_exp = k_ctx.repeat_interleave(n_anc, dim=0)
        v_exp = v_ctx.repeat_interleave(n_anc, dim=0)

        h = layer.input_layernorm(x) if hasattr(layer, "input_layernorm") else x
        bsz_a, dk, _ = h.shape
        n_q = int(getattr(self.hf_model.config, "num_attention_heads"))
        n_kv = int(getattr(self.hf_model.config, "num_key_value_heads", n_q))
        hd = self._hidden_size // n_q

        def proj(mod: nn.Module, name: str, inp: torch.Tensor) -> torch.Tensor:
            y = mod(inp)
            if layer_lora is not None and name in layer_lora:
                y = y + layer_lora[name](inp)
            return y

        q = proj(attn.q_proj, "q_proj", h).view(bsz_a, dk, n_q, hd).transpose(1, 2)
        kb = proj(attn.k_proj, "k_proj", h).view(bsz_a, dk, n_kv, hd).transpose(1, 2)
        vb = proj(attn.v_proj, "v_proj", h).view(bsz_a, dk, n_kv, hd).transpose(1, 2)

        k_all = torch.cat([k_exp, kb], dim=2)
        v_all = torch.cat([v_exp, vb], dim=2)
        if n_kv != n_q:
            rep = n_q // n_kv
            k_all = k_all.repeat_interleave(rep, dim=1)
            v_all = v_all.repeat_interleave(rep, dim=1)

        scores = torch.matmul(q, k_all.transpose(-2, -1)) * (hd**-0.5)
        scores = scores + add_mask[:, :, :, : k_all.shape[2]]
        out = torch.matmul(torch.softmax(scores.float(), dim=-1).to(x.dtype), v_all)
        out = out.transpose(1, 2).contiguous().view(bsz_a, dk, self._hidden_size)
        x = x + proj(attn.o_proj, "o_proj", out)

        m = layer.post_attention_layernorm(x) if hasattr(layer, "post_attention_layernorm") else x
        mlp_out = layer.mlp(m)
        if isinstance(mlp_out, tuple):
            mlp_out = mlp_out[0]
        if layer_lora is not None and "mlp_bypass" in layer_lora:
            mlp_out = mlp_out + layer_lora["mlp_bypass"](m)
        return x + mlp_out
