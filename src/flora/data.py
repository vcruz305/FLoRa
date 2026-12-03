"""Greedy self-rollout dataset loading and collection utilities."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import torch

from .adapters.base import LoopedModelAdapter


def load_rollouts(path: str | Path, min_output_tokens: int = 2) -> list[dict[str, Any]]:
    """Load and validate rollout JSONL rows (`prompt_ids`, `output_ids`, `domain`)."""
    p = Path(path)
    rows: list[dict[str, Any]] = []
    skipped = 0
    with p.open("r", encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if not line:
                continue
            try:
                rec = json.loads(line)
            except json.JSONDecodeError:
                skipped += 1
                continue
            p_ids = rec.get("prompt_ids")
            o_ids = rec.get("output_ids")
            if (
                not isinstance(p_ids, list)
                or not isinstance(o_ids, list)
                or len(p_ids) < 1
                or len(o_ids) < min_output_tokens
            ):
                skipped += 1
                continue
            rows.append(
                {
                    "prompt_ids": [int(t) for t in p_ids],
                    "output_ids": [int(t) for t in o_ids],
                    "domain": str(rec.get("domain") or "default"),
                }
            )
    if skipped > 0 and not rows:
        raise ValueError(f"All {skipped} records in {p} were malformed or had < {min_output_tokens} output tokens")
    return rows


@torch.no_grad()
def collect_rollouts(
    adapter: LoopedModelAdapter,
    prompts: list[dict[str, Any]],
    max_new_tokens: int,
    out_path: str | Path,
    eos_token_id: int | None = None,
    device: torch.device | str | None = None,
) -> dict[str, Any]:
    """Generate exact greedy target rollouts and save them to JSONL."""
    dev = next(adapter.parameters()).device if device is None else torch.device(device)
    adapter.eval()
    out = Path(out_path)
    out.parent.mkdir(parents=True, exist_ok=True)

    written = 0
    total_output_tokens = 0
    with out.open("w", encoding="utf-8") as fh:
        for item in prompts:
            p_ids = [int(t) for t in item["prompt_ids"]]
            domain = str(item.get("domain") or "default")
            seq = list(p_ids)
            generated: list[int] = []
            for _ in range(max_new_tokens):
                inp = torch.tensor([seq], device=dev, dtype=torch.long)
                _, logits = adapter.forward_context(inp, compute_logits=True)
                assert logits is not None
                next_tok = int(logits[0, -1, :].argmax(dim=-1).item())
                generated.append(next_tok)
                seq.append(next_tok)
                if eos_token_id is not None and next_tok == eos_token_id:
                    break
            rec = {"prompt_ids": p_ids, "output_ids": generated, "domain": domain}
            fh.write(json.dumps(rec) + "\n")
            written += 1
            total_output_tokens += len(generated)

    return {"sequences": written, "total_output_tokens": total_output_tokens, "out_path": str(out)}
