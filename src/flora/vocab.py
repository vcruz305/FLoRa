"""Out-of-sample vocabulary coverage analysis and pruned-head keep-ID export."""

from __future__ import annotations

from collections import Counter
import json
from pathlib import Path
import struct
from typing import Any


def analyze_vocab_coverage(
    train_rows: list[dict[str, Any]],
    val_rows: list[dict[str, Any]],
    vocab_size: int,
    keep_sizes: list[int] | None = None,
    special_ids: list[int] | None = None,
    draft_k: int = 7,
) -> dict[str, Any]:
    """Build frequency-ordered keep sets strictly from `train_rows` and score on `val_rows`.

    Always forces `special_ids` (e.g. EOS) into every keep set so end-of-sequence tokens
    are never pruned, and flags `< 99.5%` out-of-sample coverage because per-slot misses
    compound across multi-token draft chains.
    """
    if vocab_size <= 0:
        raise ValueError(f"vocab_size must be > 0, got {vocab_size}")
    sizes = keep_sizes if keep_sizes is not None else [16384, 32768, 65536]
    forced = sorted({int(i) for i in (special_ids or []) if 0 <= int(i) < vocab_size})

    train_out_counts: Counter[int] = Counter()
    train_all_counts: Counter[int] = Counter()
    for r in train_rows:
        for t in r["output_ids"]:
            if 0 <= t < vocab_size:
                train_out_counts[t] += 1
                train_all_counts[t] += 1
        for t in r["prompt_ids"]:
            if 0 <= t < vocab_size:
                train_all_counts[t] += 1

    val_tokens = [int(t) for r in val_rows for t in r["output_ids"] if 0 <= int(t) < vocab_size]
    val_total = max(1, len(val_tokens))

    # Rank observed tokens by output frequency, then prompt+output frequency, then ID
    ranked_observed = sorted(
        train_all_counts.keys(),
        key=lambda tid: (-train_out_counts[tid], -train_all_counts[tid], tid),
    )

    reports: dict[int, dict[str, Any]] = {}
    warnings: list[str] = []

    for raw_k in sizes:
        k = min(int(raw_k), vocab_size)
        keep: list[int] = []
        seen: set[int] = set()
        for tid in forced:
            if len(keep) < k and tid not in seen:
                keep.append(tid)
                seen.add(tid)
        for tid in ranked_observed:
            if len(keep) >= k:
                break
            if tid not in seen:
                keep.append(tid)
                seen.add(tid)
        # Pad with lowest unobserved token IDs if distinct observed < k
        fill_id = 0
        while len(keep) < k and fill_id < vocab_size:
            if fill_id not in seen:
                keep.append(fill_id)
                seen.add(fill_id)
            fill_id += 1
        keep_sorted = sorted(keep)
        keep_set = set(keep_sorted)

        hits = sum(1 for t in val_tokens if t in keep_set)
        val_cov = hits / float(val_total)
        miss_rate = 1.0 - val_cov
        expected_misses_per_round = float(draft_k) * miss_rate
        below_gate = val_cov < 0.995
        if below_gate:
            warnings.append(
                f"keep_k={k}: out-of-sample val coverage is {100.0 * val_cov:.2f}% (< 99.5% gate; "
                f"{val_total - hits}/{val_total} misses, ~{expected_misses_per_round:.3f} misses/round at k={draft_k}). "
                "Chain truncation from vocabulary misses typically cancels pruned-head latency savings at C=1."
            )
        reports[k] = {
            "keep_k": k,
            "distinct_train_tokens": len(train_all_counts),
            "val_tokens": len(val_tokens),
            "val_misses": len(val_tokens) - hits,
            "val_coverage": round(val_cov, 6),
            "expected_misses_per_round": round(expected_misses_per_round, 4),
            "passes_995_gate": not below_gate,
            "special_ids_included": all(s in keep_set for s in forced),
            "keep_ids": keep_sorted,
        }

    return {
        "vocab_size": vocab_size,
        "distinct_train_tokens": len(train_all_counts),
        "val_tokens": len(val_tokens),
        "special_ids": forced,
        "by_size": reports,
        "warnings": warnings,
    }


def save_keep_ids(ids: list[int], path: str | Path, metadata: dict[str, Any] | None = None) -> Path:
    """Save sorted vocabulary keep IDs as `.json` or little-endian `int32` `.bin`."""
    out = Path(path)
    out.parent.mkdir(parents=True, exist_ok=True)
    clean = sorted({int(i) for i in ids})
    if out.suffix == ".bin":
        out.write_bytes(struct.pack("<" + "i" * len(clean), *clean))
    else:
        payload: dict[str, Any] = {"keep_ids": clean, "count": len(clean)}
        if metadata:
            payload["metadata"] = metadata
        out.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    return out


def load_keep_ids(path: str | Path) -> list[int]:
    """Load vocabulary keep IDs from `.json` or little-endian `int32` `.bin`."""
    p = Path(path)
    if p.suffix == ".bin":
        raw = p.read_bytes()
        if len(raw) % 4 != 0:
            raise ValueError(f"Binary keep-ID file {p} has byte length {len(raw)} not divisible by 4")
        count = len(raw) // 4
        return list(struct.unpack("<" + "i" * count, raw))
    data = json.loads(p.read_text(encoding="utf-8"))
    if isinstance(data, list):
        return [int(i) for i in data]
    return [int(i) for i in data["keep_ids"]]
