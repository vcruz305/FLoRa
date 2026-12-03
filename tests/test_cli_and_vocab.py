"""Unit tests for vocabulary coverage diagnostics and unified `flora` CLI."""

from __future__ import annotations

import json
from pathlib import Path

from flora.cli import main as cli_main
from flora.vocab import analyze_vocab_coverage, load_keep_ids, save_keep_ids

CONFIG_DIR = Path(__file__).resolve().parent.parent / "examples" / "configs"


def test_vocab_coverage_forces_special_ids_and_warns_below_995(tmp_path: Path) -> None:
    train_rows = [{"prompt_ids": [1, 2], "output_ids": [1, 2, 3, 4] * 10, "domain": "d"}]
    # Val includes unseen tokens 50, 51 -> coverage < 99.5% when keep_k=5
    val_rows = [{"prompt_ids": [1, 2], "output_ids": [1, 2, 3, 4, 50, 51], "domain": "d"}]
    eos_id = 99
    res = analyze_vocab_coverage(
        train_rows=train_rows,
        val_rows=val_rows,
        vocab_size=128,
        keep_sizes=[5],
        special_ids=[eos_id],
        draft_k=7,
    )
    entry = res["by_size"][5]
    assert eos_id in entry["keep_ids"]
    assert entry["special_ids_included"] is True
    assert entry["passes_995_gate"] is False
    assert len(res["warnings"]) == 1
    assert "99.5%" in res["warnings"][0]

    # Roundtrip both JSON and little-endian int32 .bin formats
    p_json = save_keep_ids(entry["keep_ids"], tmp_path / "keep.json")
    p_bin = save_keep_ids(entry["keep_ids"], tmp_path / "keep.bin")
    assert load_keep_ids(p_json) == entry["keep_ids"]
    assert load_keep_ids(p_bin) == entry["keep_ids"]
    assert p_bin.stat().st_size == 4 * len(entry["keep_ids"])


def test_cli_plan_vocab_train_eval_export(tmp_path: Path, capsys) -> None:
    # 1. `flora plan`
    rc = cli_main(["plan", "--model-config", str(CONFIG_DIR / "looped_3x_moe_30b.json"), "--hardware", "unified-273gbs", "--json"])
    assert rc == 0
    plan_out = json.loads(capsys.readouterr().out)
    assert plan_out["verdict_c1"] == "NO-GO"
    assert plan_out["verdict_batched"] == "GO"

    # 2. `flora train --toy` (auto-generates rollouts, trains, exports best/)
    run_dir = tmp_path / "cli_run"
    rc = cli_main(["train", "--toy", "--out", str(run_dir), "--steps", "6", "--eval-every", "6", "--draft-k", "4"])
    assert rc == 0
    train_out = json.loads(capsys.readouterr().out)
    best_dir = Path(train_out["best_dir"])
    assert best_dir.is_dir()

    # 3. `flora export --verify`
    rc = cli_main(["export", "--verify", str(best_dir)])
    assert rc == 0
    ver_out = json.loads(capsys.readouterr().out)
    assert ver_out["valid"] is True

    # 4. `flora eval --toy`
    roll_path = run_dir / "toy_rollouts.jsonl"
    rc = cli_main(["eval", "--toy", "--checkpoint", str(best_dir), "--val", str(roll_path)])
    assert rc == 0
    ev_out = json.loads(capsys.readouterr().out)
    assert ev_out["tau"] >= 1.0

    # 5. `flora vocab`
    keep_out = tmp_path / "keep_32.bin"
    rc = cli_main(
        [
            "vocab",
            "--train",
            str(roll_path),
            "--val",
            str(roll_path),
            "--vocab-size",
            "96",
            "--keep-k",
            "32",
            "--special-ids",
            "95",
            "--out",
            str(keep_out),
        ]
    )
    assert rc == 0
    v_out = json.loads(capsys.readouterr().out)
    assert v_out["special_ids_included"] is True
    assert keep_out.is_file()
