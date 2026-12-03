"""Exact greedy speculative decoding cycle evaluator for FLoRa."""

from __future__ import annotations

from collections import defaultdict
from dataclasses import asdict, dataclass
from typing import Any

import torch

from .adapters.base import LoopedModelAdapter
from .config import FLoRaConfig
from .modules import FLoRaAdapterSet


@dataclass
class EvalResult:
    """Exact greedy speculative decoding metrics across validation rollouts."""

    tau: float
    slot0_cycle_start: float
    slot0_all_cuts: float
    p_cycle_start: list[float]
    by_domain: dict[str, float]
    total_tokens: int
    total_cycles: int

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@torch.no_grad()
def evaluate_greedy_tau(
    adapter: LoopedModelAdapter,
    adapters: FLoRaAdapterSet,
    cfg: FLoRaConfig,
    val_rows: list[dict[str, Any]],
    draft_k: int | None = None,
    keep_ids: list[int] | None = None,
    max_seqs: int | None = None,
    chunk_size: int = 32,
) -> EvalResult:
    """Simulate exact greedy speculative decoding cycles (`pos += accepted + 1`).

    Evaluates every cut position in one read-only prefix pass per sequence, walks
    `FactoredMarkovHead` sequentially across slots 0..K-1 using the previously drafted
    token, and reports exact cycle-start acceptance length `tau`, per-slot acceptance,
    all-cuts slot-0 accuracy, and per-domain `tau`.
    """
    dev = next(adapter.parameters()).device
    adapter.eval()
    adapters.eval()

    k = cfg.draft_k if draft_k is None else int(draft_k)
    eval_cfg = FLoRaConfig(
        draft_k=k,
        mask_mode=cfg.mask_mode,
        draft_top_k=cfg.draft_top_k,
        lora=cfg.lora,
        markov=cfg.markov,
        n_layers_per_attn_res_block=cfg.n_layers_per_attn_res_block,
        vocab_keep_ids_path=cfg.vocab_keep_ids_path,
    )
    keep_t = torch.tensor(keep_ids, device=dev, dtype=torch.long) if keep_ids is not None else None

    total_tokens = 0
    total_cycles = 0
    slot_hits = [0] * k
    all_cuts_slot0_hits = 0
    all_cuts_total = 0
    dom_tokens: dict[str, int] = defaultdict(int)
    dom_cycles: dict[str, int] = defaultdict(int)

    rows = val_rows[:max_seqs] if max_seqs is not None else val_rows
    for rec in rows:
        prompt_ids = rec["prompt_ids"]
        output_ids = rec["output_ids"]
        full = list(prompt_ids) + list(output_ids)
        p_len = len(prompt_ids)
        seq_len = len(full)
        if seq_len - p_len < 2:
            continue
        domain = str(rec.get("domain") or "default")

        ids_t = torch.tensor([full], device=dev, dtype=torch.long)
        ctx, _ = adapter.forward_context(ids_t, compute_logits=False)

        # Anchor cuts start at p_len (first generated token predicting output[1..]) through seq_len - 2
        cuts = list(range(p_len, seq_len - 1))
        drafted_by_cut: list[list[int]] = []

        for start in range(0, len(cuts), chunk_size):
            c_slice = cuts[start : start + chunk_size]
            cut_t = torch.tensor([c_slice], device=dev, dtype=torch.long)
            anchor_t = ids_t[0, cut_t]  # [1, A]
            h_draft = adapter.forward_draft(anchor_t, ctx, adapters, eval_cfg, cut_positions=cut_t)[0]  # [A, K, H]
            raw_logits = adapter.unembed(h_draft, keep_ids=keep_t)  # [A, K, V or K_keep]

            n_anc = len(c_slice)
            prev = anchor_t[0].clone()  # [A]
            slot_preds: list[torch.Tensor] = []
            for j in range(k):
                logits_j = raw_logits[:, j, :]
                if adapters.markov is not None:
                    cand_j = keep_t[None, :].expand(n_anc, -1) if keep_t is not None else None
                    logits_j = adapters.markov(logits_j, h_draft[:, j, :], prev, candidate_ids=cand_j)
                elif adapter.logit_softcap > 0.0:
                    logits_j = adapter.logit_softcap * torch.tanh(logits_j / adapter.logit_softcap)
                local_idx = logits_j.argmax(dim=-1)
                tok_j = keep_t[local_idx] if keep_t is not None else local_idx
                slot_preds.append(tok_j)
                prev = tok_j
            stacked = torch.stack(slot_preds, dim=1).tolist()  # [A, K]
            drafted_by_cut.extend(stacked)

        # All-cuts slot-0 diagnostic
        for offset, cut_pos in enumerate(cuts):
            all_cuts_total += 1
            if drafted_by_cut[offset][0] == full[cut_pos + 1]:
                all_cuts_slot0_hits += 1

        # Exact speculative decoding cycle walk: advance by (accepted + 1) tokens per round
        pos = p_len
        while pos < seq_len - 1:
            preds = drafted_by_cut[pos - p_len]
            accepted = 0
            for j in range(k):
                tpos = pos + 1 + j
                if tpos >= seq_len:
                    break
                if preds[j] == full[tpos]:
                    slot_hits[j] += 1
                    accepted += 1
                else:
                    break
            step_tokens = min(accepted + 1, seq_len - 1 - pos)
            total_tokens += step_tokens
            total_cycles += 1
            dom_tokens[domain] += step_tokens
            dom_cycles[domain] += 1
            pos += step_tokens

    tau = total_tokens / float(max(1, total_cycles))
    p_cycle = [round(h / float(max(1, total_cycles)), 4) for h in slot_hits]
    slot0_cycle = p_cycle[0] if p_cycle else 0.0
    slot0_all = all_cuts_slot0_hits / float(max(1, all_cuts_total))
    by_domain = {
        d: round(dom_tokens[d] / float(max(1, dom_cycles[d])), 4) for d in sorted(dom_cycles.keys())
    }
    return EvalResult(
        tau=round(tau, 4),
        slot0_cycle_start=round(slot0_cycle, 4),
        slot0_all_cuts=round(slot0_all, 4),
        p_cycle_start=p_cycle,
        by_domain=by_domain,
        total_tokens=total_tokens,
        total_cycles=total_cycles,
    )
