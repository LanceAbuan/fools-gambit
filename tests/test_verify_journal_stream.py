"""Contract tests for scripts/verify_journal_stream.py (FS-6b)."""
from __future__ import annotations

import importlib.util
import json
import pathlib

ROOT = pathlib.Path(__file__).resolve().parents[1]


def _load_module():
    script = ROOT / "scripts" / "verify_journal_stream.py"
    spec = importlib.util.spec_from_file_location("verify_journal_stream_under_test", script)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_aborted_game_end_star_with_zero_plies_is_accepted(tmp_path):
    module = _load_module()
    journal = tmp_path / "train_log.jsonl"
    journal.write_text(
        json.dumps(
            {
                "kind": "game_end",
                "run_id": "run-x",
                "regime": "scratch",
                "game": 0,
                "result": "*",
                "plies": 0,
                "ts": 1.0,
            }
        )
        + "\n",
        encoding="utf-8",
    )
    assert module.verify(journal) == 0


def test_malformed_lines_and_bad_results_are_contract_failures(tmp_path):
    module = _load_module()
    journal = tmp_path / "train_log.jsonl"
    lines = [
        "{not json",
        "[]",
        "42",
        json.dumps(
            {
                "kind": "game_end",
                "run_id": "run-x",
                "regime": "scratch",
                "game": 1,
                "result": "*",
                "plies": 3,
                "ts": 1.0,
            }
        ),
        json.dumps(
            {
                "kind": "game_end",
                "run_id": "run-x",
                "regime": "scratch",
                "game": 2,
                "result": "bogus",
                "plies": 0,
                "ts": 1.0,
            }
        ),
    ]
    journal.write_text("\n".join(lines) + "\n", encoding="utf-8")
    assert module.verify(journal) == 1

def test_bool_ply_and_wrong_field_types_are_contract_failures(tmp_path):
    module = _load_module()
    after_e4 = "rnbqkbnr/pppppppp/8/8/4P3/8/PPPP1PPP/RNBQKBNR b KQkq - 0 1"
    base = {
        "kind": "live",
        "run_id": "run-x",
        "regime": "scratch",
        "game": 0,
        "ply": 1,
        "move": "e2e4",
        "fen": after_e4,
        "ts": 1.0,
    }
    bad_events = [
        {**base, "ply": True},
        {**base, "move": 42},
        {**base, "fen": None},
        {**base, "game": False},
        {**base, "ts": "soon"},
    ]
    journal = tmp_path / "train_log.jsonl"
    journal.write_text(
        "\n".join(json.dumps(event) for event in bad_events) + "\n",
        encoding="utf-8",
    )
    assert module.verify(journal) == 1
