"""Stockfish Elo estimation feed: snapshot(), /api/stockfish/elo, /api/metrics."""
from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any

import pytest
from fastapi.testclient import TestClient

from server import config, db, engine, stockfish, stockfish_elo
from server.main import create_app

SNAPSHOT_KEYS = {
    "available",
    "status",
    "elo",
    "ci95",
    "elo_se",
    "bound",
    "games",
    "score_rate",
    "checkpoint",
    "tag",
    "sims",
    "updated_at",
    "calibration",
    "rungs",
    "source",
    "note",
}
SUMMARY_KEYS = {
    "available",
    "status",
    "elo",
    "ci95",
    "bound",
    "games",
    "score_rate",
    "checkpoint",
    "updated_at",
    "note",
}
RUNG_KEYS = {
    "preset",
    "games",
    "wins",
    "draws",
    "losses",
    "score_rate",
    "opponent_elo",
    "skill",
    "nodes",
}


def _paths(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> tuple[Path, Path]:
    bench = tmp_path / "sf_bench.jsonl"
    calibration = tmp_path / "sf_calibration.json"
    monkeypatch.setattr(config, "SF_BENCH_PATH", bench)
    monkeypatch.setattr(config, "SF_CALIBRATION_PATH", calibration)
    return bench, calibration


def _write_calibration(
    path: Path,
    ratings: dict[str, float],
    *,
    anchor_rung: str = "max",
    anchor_elo: float = 3400.0,
    ts: float = 100.0,
) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "kind": "sf_calibration",
        "ts": ts,
        "iso": "2026-12-17T00:00:00+00:00",
        "anchor": {"rung": anchor_rung, "elo": anchor_elo},
        "pairs": [],
        "ratings": ratings,
    }
    path.write_text(json.dumps(payload), encoding="utf-8")


def _bench_row(
    preset: str,
    wins: int,
    draws: int,
    losses: int,
    *,
    ts: float = 200.0,
    tag: str = "champ-a",
    checkpoint: str = "ckpt-a.pt",
    sims: int = 128,
    skill: int = 2,
    nodes: int = 300,
) -> dict[str, Any]:
    return {
        "kind": "sf_bench",
        "ts": ts,
        "iso": "2026-12-17T00:00:00+00:00",
        "checkpoint": checkpoint,
        "tag": tag,
        "regime": "scratch",
        "sims": sims,
        "max_plies": 200,
        "preset": preset,
        "skill": skill,
        "nodes": nodes,
        "games": wins + draws + losses,
        "wins": wins,
        "draws": draws,
        "losses": losses,
        "score_rate": round((wins + 0.5 * draws) / (wins + draws + losses), 4),
        "games_detail": [],
    }


def _write_jsonl(path: Path, lines: list[str | dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    rendered = [line if isinstance(line, str) else json.dumps(line) for line in lines]
    path.write_text("\n".join(rendered) + "\n", encoding="utf-8")


def _analytic_case(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Symmetric rungs (1000/1200): scores 6.5/10 and 3.5/10 fit exactly 1100."""
    bench, calibration = _paths(tmp_path, monkeypatch)
    _write_calibration(calibration, {"weak": 1000.0, "strong": 1200.0})
    _write_jsonl(
        bench,
        [
            _bench_row("weak", 6, 1, 3, ts=200.0, skill=2, nodes=300),
            _bench_row("strong", 3, 1, 6, ts=201.0, skill=12, nodes=80_000),
        ],
    )


@pytest.fixture()
def client(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Any:
    monkeypatch.setattr(config, "DB_PATH", tmp_path / "stockfish-elo.db")
    monkeypatch.setattr(config, "METRICS_PATH", tmp_path / "metrics.json")
    monkeypatch.setattr(config, "ARENA_LEDGER_PATH", tmp_path / "arena.jsonl")
    monkeypatch.setattr(config, "TRAIN_LOG_PATH", tmp_path / "train_log.jsonl")
    monkeypatch.setattr(config, "SF_BENCH_PATH", tmp_path / "sf_bench.jsonl")
    monkeypatch.setattr(config, "SF_CALIBRATION_PATH", tmp_path / "sf_calibration.json")
    db.reset_for_tests()
    engine.reset_for_tests()
    with TestClient(create_app()) as c:
        yield c


def test_missing_files_unmeasured(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    _paths(tmp_path, monkeypatch)
    monkeypatch.setattr(stockfish, "resolve_binary", lambda: "fake-stockfish")
    snap = stockfish_elo.snapshot()
    assert set(snap) == SNAPSHOT_KEYS
    assert snap["available"] is True
    assert snap["status"] == "unmeasured"
    assert snap["elo"] is None
    assert snap["ci95"] is None and snap["elo_se"] is None and snap["bound"] is None
    assert snap["games"] == 0 and snap["score_rate"] is None
    assert snap["checkpoint"] is None and snap["tag"] is None and snap["sims"] is None
    assert snap["updated_at"] is None and snap["calibration"] is None
    assert snap["rungs"] == []
    assert snap["source"] == "data/sf_bench.jsonl"
    assert "calibration" in snap["note"].lower()


def test_binary_missing_without_data(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    _paths(tmp_path, monkeypatch)
    monkeypatch.setattr(stockfish, "resolve_binary", lambda: None)
    snap = stockfish_elo.snapshot()
    assert snap["available"] is False
    assert snap["status"] == "binary_missing"
    assert snap["elo"] is None
    assert "binary" in snap["note"].lower()


def test_malformed_calibration_is_error_not_exception(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    bench, calibration = _paths(tmp_path, monkeypatch)
    monkeypatch.setattr(stockfish, "resolve_binary", lambda: "fake-stockfish")
    calibration.write_text("{not json", encoding="utf-8")
    _write_jsonl(bench, [_bench_row("weak", 1, 0, 1)])
    snap = stockfish_elo.snapshot()
    assert snap["status"] == "error"
    assert snap["elo"] is None
    assert snap["note"]


def test_malformed_lines_and_rows_ignored(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    bench, calibration = _paths(tmp_path, monkeypatch)
    monkeypatch.setattr(stockfish, "resolve_binary", lambda: "fake-stockfish")
    _write_calibration(calibration, {"weak": 1000.0, "strong": 1200.0})
    _write_jsonl(
        bench,
        [
            "not json at all",
            "[]",
            ('{"kind": "sf_bench", "preset": "weak", "games": NaN, "wins": 0, '
             '"draws": 0, "losses": 0, "ts": 1.0}'),
            {"kind": "sf_bench", "preset": "weak", "games": 10, "draws": 0,
             "losses": 0, "ts": 150.0},  # missing wins -> malformed
            {"kind": "sf_bench", "preset": "weak", "games": 0, "wins": 0,
             "draws": 0, "losses": 0, "ts": 150.0},  # games must be > 0
            {"kind": "sf_bench", "preset": "weak", "games": 10, "wins": 5,
             "draws": 0, "losses": 1, "ts": 150.0},  # sum mismatch
            {"kind": "other", "preset": "weak", "games": 10, "wins": 5,
             "draws": 0, "losses": 5, "ts": 150.0},  # wrong kind -> ignored
            _bench_row("weak", 6, 1, 3, ts=200.0),
            _bench_row("strong", 3, 1, 6, ts=201.0),
            '{"kind": "sf_bench", "preset": "strong", "gam',  # truncated line
        ],
    )
    snap = stockfish_elo.snapshot()
    assert snap["status"] == "estimated"
    assert snap["elo"] == pytest.approx(1100.0, abs=0.15)
    assert snap["games"] == 20
    assert len(snap["rungs"]) == 2
    assert "malformed" in snap["note"]


def test_estimated_elo_two_presets_analytic_and_ci(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    _analytic_case(tmp_path, monkeypatch)
    monkeypatch.setattr(stockfish, "resolve_binary", lambda: "fake-stockfish")
    snap = stockfish_elo.snapshot()
    assert snap["status"] == "estimated"
    assert snap["available"] is True
    assert snap["elo"] == pytest.approx(1100.0, abs=0.15)
    assert snap["bound"] is None
    expected_se = (400.0 / math.log(10.0)) / math.sqrt(20 * 0.64 * 0.36)
    assert snap["elo_se"] == pytest.approx(expected_se, rel=1e-3)
    assert snap["ci95"] is not None
    assert snap["ci95"][0] == pytest.approx(1100.0 - 1.96 * expected_se, abs=1.0)
    assert snap["ci95"][1] == pytest.approx(1100.0 + 1.96 * expected_se, abs=1.0)
    assert snap["ci95"][0] < snap["elo"] < snap["ci95"][1]
    assert snap["games"] == 20
    assert snap["score_rate"] == pytest.approx(0.5)
    assert snap["checkpoint"] == "ckpt-a.pt"
    assert snap["tag"] == "champ-a"
    assert snap["sims"] == 128
    assert snap["updated_at"] == pytest.approx(201.0)
    assert snap["calibration"] == {
        "anchor_rung": "max",
        "anchor_elo": 3400.0,
        "updated_at": 100.0,
    }
    assert [rung["preset"] for rung in snap["rungs"]] == ["weak", "strong"]
    for rung in snap["rungs"]:
        assert set(rung) == RUNG_KEYS
    weak, strong = snap["rungs"]
    assert weak["opponent_elo"] == 1000.0
    assert weak["score_rate"] == pytest.approx(0.65)
    assert weak["skill"] == 2 and weak["nodes"] == 300
    assert strong["opponent_elo"] == 1200.0
    assert strong["score_rate"] == pytest.approx(0.35)
    assert strong["skill"] == 12 and strong["nodes"] == 80_000
    assert "estimated" in snap["note"].lower()


def test_zero_score_gives_upper_bound(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    bench, calibration = _paths(tmp_path, monkeypatch)
    monkeypatch.setattr(stockfish, "resolve_binary", lambda: "fake-stockfish")
    _write_calibration(calibration, {"weak": 1000.0, "strong": 1200.0})
    _write_jsonl(
        bench,
        [
            _bench_row("weak", 0, 0, 10, ts=200.0),
            _bench_row("strong", 0, 0, 5, ts=201.0),
        ],
    )
    snap = stockfish_elo.snapshot()
    assert snap["status"] == "estimated"
    assert snap["elo"] is None
    assert snap["ci95"] is None and snap["elo_se"] is None
    expected = 1000.0 + (-400.0 * math.log10(1.0 / 0.02 - 1.0))
    assert snap["bound"]["kind"] == "upper"
    assert snap["bound"]["elo"] == pytest.approx(expected, abs=1e-6)
    assert snap["games"] == 15
    assert snap["score_rate"] == 0.0
    assert "upper bound" in snap["note"].lower()


def test_all_scored_gives_lower_bound(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    bench, calibration = _paths(tmp_path, monkeypatch)
    monkeypatch.setattr(stockfish, "resolve_binary", lambda: "fake-stockfish")
    _write_calibration(calibration, {"weak": 1000.0, "strong": 1200.0})
    _write_jsonl(
        bench,
        [
            _bench_row("weak", 10, 0, 0, ts=200.0),
            _bench_row("strong", 5, 0, 0, ts=201.0),
        ],
    )
    snap = stockfish_elo.snapshot()
    assert snap["status"] == "estimated"
    assert snap["elo"] is None
    expected = 1200.0 + (-400.0 * math.log10(1.0 / 0.98 - 1.0))
    assert snap["bound"]["kind"] == "lower"
    assert snap["bound"]["elo"] == pytest.approx(expected, abs=1e-6)
    assert snap["games"] == 15
    assert snap["score_rate"] == 1.0


def test_selection_newest_group_latest_row_per_preset(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    bench, calibration = _paths(tmp_path, monkeypatch)
    monkeypatch.setattr(stockfish, "resolve_binary", lambda: "fake-stockfish")
    _write_calibration(calibration, {"weak": 1000.0, "strong": 1200.0})
    _write_jsonl(
        bench,
        [
            # older tag/checkpoint group
            _bench_row("weak", 0, 0, 10, ts=100.0, tag="old", checkpoint="old.pt"),
            _bench_row("strong", 0, 0, 10, ts=101.0, tag="old", checkpoint="old.pt"),
            # newest group: an earlier weak row is superseded by the ts=300 row
            _bench_row("weak", 0, 0, 10, ts=200.0, tag="new", checkpoint="new.pt"),
            _bench_row("weak", 6, 1, 3, ts=300.0, tag="new", checkpoint="new.pt"),
            _bench_row("strong", 3, 1, 6, ts=301.0, tag="new", checkpoint="new.pt"),
            # uncalibrated preset ignored even though it is newer
            _bench_row("max", 5, 0, 0, ts=999.0, tag="new", checkpoint="new.pt"),
        ],
    )
    snap = stockfish_elo.snapshot()
    assert snap["status"] == "estimated"
    assert snap["elo"] == pytest.approx(1100.0, abs=0.15)
    assert snap["checkpoint"] == "new.pt"
    assert snap["tag"] == "new"
    assert snap["games"] == 20
    assert snap["updated_at"] == pytest.approx(301.0)
    assert [r["preset"] for r in snap["rungs"]] == ["weak", "strong"]
    assert snap["rungs"][0]["wins"] == 6  # latest weak row, not the older 0-10 one


def test_binary_missing_with_stored_data_still_estimates(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    _analytic_case(tmp_path, monkeypatch)
    monkeypatch.setattr(stockfish, "resolve_binary", lambda: None)
    snap = stockfish_elo.snapshot()
    assert snap["available"] is False
    assert snap["status"] == "estimated"
    assert snap["elo"] == pytest.approx(1100.0, abs=0.15)


def test_metrics_snapshot_includes_stockfish_elo_summary(
    client: TestClient, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    _analytic_case(tmp_path, monkeypatch)
    monkeypatch.setattr(stockfish, "resolve_binary", lambda: "fake-stockfish")
    r = client.get("/api/metrics")
    assert r.status_code == 200
    body = r.json()
    assert body["stockfish_elo"]["status"] == "estimated"
    assert body["stockfish_elo"]["elo"] == pytest.approx(1100.0, abs=0.15)
    assert set(body["stockfish_elo"]) == SUMMARY_KEYS
    # Additive: existing pinned metrics keys remain present.
    assert {"elo", "loss", "win_rate", "games_played"} <= set(body)


def test_metrics_snapshot_survives_stockfish_summary_failure(
    client: TestClient, monkeypatch: pytest.MonkeyPatch
):
    def boom() -> dict[str, Any]:
        raise RuntimeError("summary exploded")

    monkeypatch.setattr(stockfish_elo, "summary", boom)
    r = client.get("/api/metrics")
    assert r.status_code == 200
    body = r.json()
    assert body["stockfish_elo"]["status"] == "error"
    assert set(body["stockfish_elo"]) == SUMMARY_KEYS


def test_stockfish_elo_endpoint_shape(
    client: TestClient, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    _analytic_case(tmp_path, monkeypatch)
    monkeypatch.setattr(stockfish, "resolve_binary", lambda: "fake-stockfish")
    r = client.get("/api/stockfish/elo")
    assert r.status_code == 200
    body = r.json()
    assert set(body) == SNAPSHOT_KEYS
    assert body["status"] == "estimated"
    assert body["available"] is True
    assert body["elo"] == pytest.approx(1100.0, abs=0.15)
    assert body["source"] == "data/sf_bench.jsonl"
    assert isinstance(body["ci95"], list) and len(body["ci95"]) == 2
    assert isinstance(body["rungs"], list) and len(body["rungs"]) == 2
    assert set(body["rungs"][0]) == RUNG_KEYS
    assert set(body["calibration"]) == {"anchor_rung", "anchor_elo", "updated_at"}


def test_stockfish_elo_endpoint_handles_missing_data(client: TestClient):
    r = client.get("/api/stockfish/elo")
    assert r.status_code == 200
    body = r.json()
    assert set(body) == SNAPSHOT_KEYS
    assert body["status"] in {"unmeasured", "binary_missing", "error"}
    assert body["elo"] is None
    assert body["bound"] is None
    assert body["games"] == 0
    assert body["note"]