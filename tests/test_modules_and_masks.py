"""Unit tests for attention masks, LoRA zero-init, Markov head, and boundary guards."""

from __future__ import annotations

import pytest
import torch

from flora.adapters import ToyLoopedTransformer
from flora.config import FLoRaConfig, LoRAConfig, MarkovConfig
from flora.mask import build_draft_mask, to_additive_mask
from flora.modules import FLoRaAdapterSet, FactoredMarkovHead, LowRankAdapter, is_attn_res_boundary


def test_slot0_clean_bidir_blocks_future_mask_leakage() -> None:
    ctx_len, draft_k = 10, 6
    mask = build_draft_mask(ctx_len, draft_k, mode="slot0_clean_bidir")
    assert mask.shape == (draft_k, ctx_len + draft_k)
    assert mask.dtype == torch.bool
    # Every draft row sees all committed prefix tokens
    assert mask[:, :ctx_len].all()
    # Row 0 (anchor) sees itself ONLY inside the draft block — zero leakage from future mask slots
    assert bool(mask[0, ctx_len]) is True
    assert not mask[0, ctx_len + 1 :].any()
    # Rows 1..draft_k-1 attend bidirectionally across the whole draft block
    assert mask[1:, ctx_len:].all()

    add = to_additive_mask(mask)
    assert torch.all(add[mask] == 0.0)
    assert torch.all(torch.isneginf(add[~mask]))


def test_full_bidir_and_causal_masks() -> None:
    m_bidir = build_draft_mask(4, 4, mode="full_bidir")
    assert m_bidir.all()

    m_causal = build_draft_mask(4, 4, mode="causal")
    assert m_causal[:, :4].all()
    expected_tril = torch.tril(torch.ones((4, 4), dtype=torch.bool))
    assert torch.equal(m_causal[:, 4:], expected_tril)


def test_physical_layer_attn_res_boundary_regression() -> None:
    # Active subset [18, 19, 20, 21, 22, 23] with block size n=6:
    # Physical layer 18 IS a boundary (18 % 6 == 0); active-subset index 0 would wrongly say False!
    active_subset = [18, 19, 20, 21, 22, 23]
    physical_flags = [is_attn_res_boundary(layer_idx, 6) for layer_idx in active_subset]
    assert physical_flags == [True, False, False, False, False, False]
    # Physical layer 0 is never a boundary
    assert is_attn_res_boundary(0, 6) is False
    # Disabled when n=0
    assert is_attn_res_boundary(18, 0) is False


def test_low_rank_adapter_zero_init_identity() -> None:
    lora = LowRankAdapter(in_features=32, out_features=48, rank=8, alpha=16.0)
    x = torch.randn(2, 5, 32)
    delta = lora(x)
    assert delta.shape == (2, 5, 48)
    assert torch.equal(delta, torch.zeros_like(delta))


def test_factored_markov_head_zero_init_and_candidate_equivalence() -> None:
    torch.manual_seed(0)
    vocab, hidden, rank = 64, 32, 16
    head = FactoredMarkovHead(vocab, hidden, rank=rank, softcap=30.0, softcap_mode="after_correction")
    raw = torch.randn(3, vocab) * 5.0
    h = torch.randn(3, hidden)
    prev = torch.tensor([1, 7, 19])

    # Zero-init out_proj -> bias is 0, so output equals exact softcap(raw)
    out0 = head(raw, h, prev)
    expected0 = 30.0 * torch.tanh(raw / 30.0)
    assert torch.allclose(out0, expected0, atol=1e-6)

    # Non-zero out_proj -> candidate_ids fast path must match full-vocab path exactly
    with torch.no_grad():
        head.out_proj.normal_(std=0.1)
    full_out = head(raw, h, prev)
    cand_ids = torch.tensor([[0, 5, 11, 22], [2, 3, 4, 63], [10, 20, 30, 40]])
    cand_raw = torch.gather(raw, 1, cand_ids)
    cand_out = head(cand_raw, h, prev, candidate_ids=cand_ids)
    ref_cand = torch.gather(full_out, 1, cand_ids)
    assert (cand_out - ref_cand).abs().max().item() < 1e-5

    # Check before_correction vs after_correction differ when bias is large
    head_before = FactoredMarkovHead(vocab, hidden, rank=rank, softcap=10.0, softcap_mode="before_correction")
    head_before.load_state_dict(head.state_dict())
    head_after = FactoredMarkovHead(vocab, hidden, rank=rank, softcap=10.0, softcap_mode="after_correction")
    head_after.load_state_dict(head.state_dict())
    big_raw = torch.full((3, vocab), 25.0)
    assert not torch.allclose(head_before(big_raw, h, prev), head_after(big_raw, h, prev))


def test_toy_looped_draft_never_mutates_kv_cache_and_step0_identity() -> None:
    model = ToyLoopedTransformer(
        vocab_size=64,
        hidden_size=32,
        n_layers=6,
        core_start=2,
        core_layers=2,
        loop_passes=3,
        num_heads=4,
        num_kv_heads=2,
        mlp_dim=64,
        num_experts=4,
        verify_top_k=2,
        n_layers_per_attn_res_block=3,
        seed=3,
    )
    ids = torch.randint(0, 60, (2, 12))
    ctx, _ = model.forward_context(ids, compute_logits=False)
    kv_before = {k: (v[0].clone(), v[1].clone()) for k, v in ctx.kv_cache.items()}

    cfg = FLoRaConfig(
        draft_k=5,
        mask_mode="slot0_clean_bidir",
        lora=LoRAConfig(rank=8, alpha=8.0, mlp_bypass_rank=8, router_lora_rank=4),
        markov=MarkovConfig(enabled=True, rank=8),
        n_layers_per_attn_res_block=3,
    )
    specs = {i: model.layer_specs(i) for i in range(model.num_layers)}
    adapters = FLoRaAdapterSet(specs, model.hidden_size, model.vocab_size, cfg)

    anchors = ids[:, -1]
    h_with_zero_lora = model.forward_draft(anchors, ctx, adapters, cfg)
    assert h_with_zero_lora.shape == (2, 5, 32)

    # Confirm KV cache tensors are bit-identical after forward_draft
    for layer_idx, (k0, v0) in kv_before.items():
        k1, v1 = ctx.kv_cache[layer_idx]
        assert torch.equal(k0, k1)
        assert torch.equal(v0, v1)

    # Confirm zero-init LoRA produces identical draft hidden states to empty adapters
    empty_cfg = FLoRaConfig(
        draft_k=5,
        mask_mode="slot0_clean_bidir",
        lora=LoRAConfig(rank=8, alpha=8.0, target_modules=(), mlp_bypass_rank=0, router_lora_rank=0),
        markov=MarkovConfig(enabled=False),
        n_layers_per_attn_res_block=3,
    )
    empty_adapters = FLoRaAdapterSet(specs, model.hidden_size, model.vocab_size, empty_cfg)
    h_base = model.forward_draft(anchors, ctx, empty_adapters, empty_cfg)
    assert torch.allclose(h_with_zero_lora, h_base, atol=1e-6)
