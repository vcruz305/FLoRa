"""FLoRa self-speculative adapter trainer (pure CE + optional scale-matched KL + Markov)."""

from __future__ import annotations

import json
import math
from pathlib import Path
import random
import time
from typing import Any

import torch
import torch.nn.functional as F

from .adapters.base import LoopedModelAdapter
from .config import FLoRaConfig, TrainConfig
from .eval import EvalResult, evaluate_greedy_tau
from .exporter import export_checkpoint
from .modules import FLoRaAdapterSet


class FLoRaTrainer:
    """Trains frozen-base Floodgates LoRA adapters and factored Markov head on greedy rollouts."""

    def __init__(
        self,
        adapter: LoopedModelAdapter,
        flora_cfg: FLoRaConfig,
        train_cfg: TrainConfig,
        device: torch.device | str | None = None,
    ) -> None:
        self.adapter = adapter
        self.flora_cfg = flora_cfg
        self.train_cfg = train_cfg
        self.device = (
            torch.device("cuda" if torch.cuda.is_available() else "cpu")
            if device is None
            else torch.device(device)
        )

        # Strictly freeze every base target weight
        self.adapter.to(self.device)
        self.adapter.eval()
        for p in self.adapter.parameters():
            p.requires_grad_(False)

        specs_by_idx = {idx: self.adapter.layer_specs(idx) for idx in range(self.adapter.num_layers)}
        self.adapters = FLoRaAdapterSet(
            layer_specs_by_idx=specs_by_idx,
            hidden_size=self.adapter.hidden_size,
            vocab_size=self.adapter.vocab_size,
            cfg=flora_cfg,
        ).to(self.device)

    def _apply_target_softcap(self, logits: torch.Tensor) -> torch.Tensor:
        cap = self.adapter.logit_softcap
        if cap > 0.0:
            return cap * torch.tanh(logits / cap)
        return logits

    def _sample_batch(
        self, rows: list[dict[str, Any]], indices: list[int], rng: random.Random
    ) -> dict[str, Any]:
        dk = self.flora_cfg.draft_k
        n_anc = self.train_cfg.anchors_per_seq
        seqs: list[tuple[list[int], list[int]]] = []
        for idx in indices:
            r = rows[idx]
            full = list(r["prompt_ids"]) + list(r["output_ids"])
            p_len = len(r["prompt_ids"])
            lo = p_len
            hi = len(full) - 1
            cuts = [rng.randrange(lo, hi) for _ in range(n_anc)]
            seqs.append((full, cuts))

        bsz = len(seqs)
        max_t = max(len(f) for f, _ in seqs)
        ids = torch.zeros((bsz, max_t), dtype=torch.long)
        lens = torch.zeros((bsz,), dtype=torch.long)
        for b, (f, _) in enumerate(seqs):
            ids[b, : len(f)] = torch.tensor(f, dtype=torch.long)
            lens[b] = len(f)

        cut = torch.tensor([c for _, c in seqs], dtype=torch.long)  # [B, A]
        offsets = torch.arange(1, dk + 1, dtype=torch.long)
        tpos = cut[:, :, None] + offsets[None, None, :]  # [B, A, K]
        valid = tpos < lens[:, None, None]

        ids_exp = ids[:, None, :].expand(bsz, n_anc, max_t)
        y = torch.gather(ids_exp, 2, tpos.clamp(max=max_t - 1))
        prev_pos = (tpos - 1).clamp(min=0, max=max_t - 1)
        prev = torch.gather(ids_exp, 2, prev_pos)
        anchor = torch.gather(ids_exp, 2, cut[:, :, None]).squeeze(-1)

        return {
            "ids": ids.to(self.device),
            "cut": cut.to(self.device),
            "y": y.to(self.device),
            "prev": prev.to(self.device),
            "prev_pos": prev_pos.to(self.device),
            "valid": valid.to(self.device),
            "anchor": anchor.to(self.device),
        }

    def compute_loss(self, batch: dict[str, Any]) -> tuple[torch.Tensor, dict[str, float]]:
        """Compute prefix-weighted pure CE + optional scale-matched KL + Markov CE."""
        cfg = self.train_cfg
        dk = self.flora_cfg.draft_k
        use_kl = cfg.kl_weight > 0.0

        with torch.no_grad():
            ctx, teacher_logits = self.adapter.forward_context(batch["ids"], compute_logits=use_kl)

        use_amp = self.device.type == "cuda" and cfg.dtype in ("bf16", "bfloat16")
        with torch.autocast(device_type=self.device.type, dtype=torch.bfloat16, enabled=use_amp):
            h_draft = self.adapter.forward_draft(
                batch["anchor"], ctx, self.adapters, self.flora_cfg, cut_positions=batch["cut"]
            )  # [B, A, K, H]
            raw_logits = self.adapter.unembed(h_draft).float()

        y = batch["y"]
        valid_f = batch["valid"].float()
        slot_w = torch.exp(-torch.arange(dk, device=self.device, dtype=torch.float32) / max(cfg.prefix_decay, 1e-6))
        wts = slot_w.view(1, 1, dk) * valid_f
        denom = wts.sum().clamp(min=1.0)

        # Match target softcap on student logits whenever softcapping is active
        student_logits = self._apply_target_softcap(raw_logits)
        logp_raw = F.log_softmax(student_logits, dim=-1)
        ce_raw = -logp_raw.gather(-1, y[..., None]).squeeze(-1)
        per_pos = ce_raw

        kl_val = 0.0
        if use_kl and teacher_logits is not None:
            bsz = batch["ids"].shape[0]
            b_idx = torch.arange(bsz, device=self.device)[:, None, None]
            t_lg = teacher_logits[b_idx, batch["prev_pos"]].float()
            topk = min(cfg.kl_topk, t_lg.shape[-1])
            tv, ti = t_lg.topk(topk, dim=-1)
            tp = torch.softmax(tv, dim=-1)
            kl = (tp * (torch.log(tp.clamp_min(1e-12)) - logp_raw.gather(-1, ti))).sum(dim=-1)
            per_pos = (1.0 - cfg.kl_weight) * ce_raw + cfg.kl_weight * kl
            kl_val = float((kl * valid_f).sum().item() / valid_f.sum().clamp(min=1.0).item())

        mk_val = 0.0
        if self.adapters.markov is not None and cfg.markov_loss_weight > 0.0:
            z_mk = self.adapters.markov(raw_logits, h_draft, batch["prev"])
            ce_mk = -F.log_softmax(z_mk, dim=-1).gather(-1, y[..., None]).squeeze(-1)
            per_pos = per_pos + cfg.markov_loss_weight * ce_mk
            mk_val = float((ce_mk * valid_f).sum().item() / valid_f.sum().clamp(min=1.0).item())

        loss = (per_pos * wts).sum() / denom
        with torch.no_grad():
            raw_acc = float(((raw_logits.argmax(dim=-1) == y).float() * valid_f).sum().item() / valid_f.sum().clamp(min=1.0).item())
            ce_mean = float((ce_raw * valid_f).sum().item() / valid_f.sum().clamp(min=1.0).item())
        return loss, {"loss": float(loss.detach().item()), "ce_raw": ce_mean, "kl": kl_val, "ce_markov": mk_val, "token_acc": raw_acc}

    def train(
        self,
        train_rows: list[dict[str, Any]],
        val_rows: list[dict[str, Any]],
        out_dir: str | Path,
        keep_ids: list[int] | None = None,
    ) -> dict[str, Any]:
        """Run the full FLoRa training loop with periodic greedy-tau eval and best export."""
        if not train_rows:
            raise ValueError("train_rows must be non-empty")
        cfg = self.train_cfg
        out = Path(out_dir)
        out.mkdir(parents=True, exist_ok=True)

        params = [p for p in self.adapters.parameters() if p.requires_grad]
        opt = torch.optim.AdamW(params, lr=cfg.lr, betas=(0.9, 0.95), weight_decay=cfg.weight_decay)

        warm = max(1, cfg.warmup_steps)
        ratio = cfg.lr_min / max(cfg.lr, 1e-12)

        def lr_scale(step_idx: int) -> float:
            if step_idx < warm:
                return float(step_idx + 1) / float(warm)
            prog = min(1.0, float(step_idx - warm) / float(max(1, cfg.steps - warm)))
            return ratio + (1.0 - ratio) * 0.5 * (1.0 + math.cos(math.pi * prog))

        sched = torch.optim.lr_scheduler.LambdaLR(opt, lr_scale)
        rng = random.Random(cfg.seed)
        order = list(range(len(train_rows)))
        rng.shuffle(order)
        ptr = 0

        baseline_eval: EvalResult | None = None
        if val_rows:
            baseline_eval = evaluate_greedy_tau(self.adapter, self.adapters, self.flora_cfg, val_rows, keep_ids=keep_ids)

        best_tau = baseline_eval.tau if baseline_eval is not None else -1.0
        best_step = 0
        export_dtype = "fp32" if self.device.type == "cpu" else cfg.dtype
        export_checkpoint(
            self.adapters,
            self.flora_cfg,
            out / "best",
            metadata={"step": 0, "eval": baseline_eval.to_dict() if baseline_eval else None},
            dtype=export_dtype,
        )

        history: list[dict[str, Any]] = []
        t0 = time.time()
        log_path = out / "train_log.jsonl"
        with log_path.open("w", encoding="utf-8") as log_fh:
            for step in range(1, cfg.steps + 1):
                self.adapters.train()
                opt.zero_grad(set_to_none=True)
                acc_loss = 0.0
                last_metrics: dict[str, float] = {}
                for _ in range(cfg.grad_accum):
                    if ptr + cfg.batch_size > len(order):
                        rng.shuffle(order)
                        ptr = 0
                    batch_idx = order[ptr : ptr + min(cfg.batch_size, len(order))]
                    ptr += len(batch_idx)
                    batch = self._sample_batch(train_rows, batch_idx, rng)
                    loss, metrics = self.compute_loss(batch)
                    (loss / float(cfg.grad_accum)).backward()
                    acc_loss += float(loss.detach().item()) / float(cfg.grad_accum)
                    last_metrics = metrics

                grad_norm = float(torch.nn.utils.clip_grad_norm_(params, cfg.grad_clip).item())
                opt.step()
                sched.step()

                rec: dict[str, Any] = {
                    "step": step,
                    "loss": round(acc_loss, 5),
                    "ce_raw": round(last_metrics.get("ce_raw", 0.0), 5),
                    "kl": round(last_metrics.get("kl", 0.0), 5),
                    "ce_markov": round(last_metrics.get("ce_markov", 0.0), 5),
                    "token_acc": round(last_metrics.get("token_acc", 0.0), 4),
                    "grad_norm": round(grad_norm, 4),
                    "lr": float(sched.get_last_lr()[0]),
                    "elapsed_s": round(time.time() - t0, 2),
                }

                if val_rows and (step % max(1, cfg.eval_every) == 0 or step == cfg.steps):
                    ev = evaluate_greedy_tau(self.adapter, self.adapters, self.flora_cfg, val_rows, keep_ids=keep_ids)
                    rec["eval"] = ev.to_dict()
                    if ev.tau >= best_tau:
                        best_tau = ev.tau
                        best_step = step
                        export_checkpoint(
                            self.adapters,
                            self.flora_cfg,
                            out / "best",
                            metadata={"step": step, "eval": ev.to_dict()},
                            dtype=export_dtype,
                        )

                history.append(rec)
                log_fh.write(json.dumps(rec) + "\n")
                log_fh.flush()

        return {
            "baseline_tau": baseline_eval.tau if baseline_eval else None,
            "best_tau": best_tau,
            "best_step": best_step,
            "steps": cfg.steps,
            "initial_loss": history[0]["loss"] if history else None,
            "final_loss": history[-1]["loss"] if history else None,
            "best_dir": str(out / "best"),
            "log_path": str(log_path),
        }
