"""Ledger + metrics feed tests (§5.1): JSONL shape, Elo recompute, atomic metrics."""
import os
import pathlib
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

import json

from training.ledger import (
    ArenaLedger,
    LedgerEntry,
    MetricsWriter,
    recompute_elos,
)


class TestArenaLedger:
    def test_append_writes_jsonl_lines(self, tmp_path):
        ledger = ArenaLedger(tmp_path / "arena.jsonl")
        ledger.append(
            LedgerEntry(
                run_id="r1", regime="scratch", checkpoint="ck1", opponent="none",
                games=0, wins=0, draws=0, elo=800.0, kind="baseline", promoted=True,
            )
        )
        ledger.append(
            LedgerEntry(
                run_id="r1", regime="scratch", checkpoint="ck2", opponent="ck1",
                games=4, wins=3, draws=1, elo=824.0, losses=0,
            )
        )
        lines = (tmp_path / "arena.jsonl").read_text(encoding="utf-8").strip().splitlines()
        assert len(lines) == 2
        first = json.loads(lines[0])
        # §5.1 required keys
        for key in ("run_id", "regime", "checkpoint", "opponent", "games", "wins", "draws", "elo"):
            assert key in first
        assert first["opponent"] == "none"
        # §5.1: arena rows carry the SQLite games.kind tag; seed rows are baseline
        assert first["kind"] == "baseline"
        assert json.loads(lines[1])["kind"] == "arena"

    def test_read_roundtrip(self, tmp_path):
        ledger = ArenaLedger(tmp_path / "arena.jsonl")
        entry = LedgerEntry(
            run_id="r9", regime="hybrid", checkpoint="a", opponent="b",
            games=10, wins=6, draws=2, elo=813.4, losses=2,
        )
        ledger.append(entry)
        rows = ledger.read()
        assert len(rows) == 1
        assert rows[0]["checkpoint"] == "a"
        assert rows[0]["games"] == 10
        assert abs(rows[0]["elo"] - 813.4) < 1e-9

    def test_read_empty_when_missing(self, tmp_path):
        assert ArenaLedger(tmp_path / "missing.jsonl").read() == []

    def test_corrupt_lines_skipped(self, tmp_path):
        path = tmp_path / "arena.jsonl"
        path.write_text(
            '{"checkpoint": "good", "games": 2, "wins": 1, "draws": 1, "opponent": "x"}\n'
            "NOT JSON AT ALL\n",
            encoding="utf-8",
        )
        rows = ArenaLedger(path).read()
        assert len(rows) == 1
        assert rows[0]["checkpoint"] == "good"


class TestRecomputeElos:
    def test_baseline_champion_gets_base_elo(self):
        rows = [{"checkpoint": "ck1", "opponent": "none", "games": 0}]
        elos = recompute_elos(rows, base_elo=800.0)
        assert elos["ck1"] == 800.0

    def test_beating_the_champion_raises_candidate(self):
        rows = [
            {"checkpoint": "ck1", "opponent": "none", "games": 0},
            {"checkpoint": "ck2", "opponent": "ck1", "games": 10, "wins": 9, "draws": 1},
        ]
        elos = recompute_elos(rows, base_elo=800.0, k_factor=32.0)
        assert elos["ck2"] > 800.0
        assert elos["ck1"] < 800.0

    def test_elo_matches_manual_k_factor_update(self):
        rows = [{"checkpoint": "ck2", "opponent": "ck1", "games": 10, "wins": 9, "draws": 1}]
        elos = recompute_elos(rows, base_elo=800.0, k_factor=32.0)
        expected = 1.0 / (1.0 + 10.0 ** 0.0)
        residual = (9.0 + 0.5) - 10.0 * expected
        assert abs(elos["ck2"] - (800.0 + 32.0 * residual)) < 1e-9
        assert abs(elos["ck1"] - (800.0 - 32.0 * residual)) < 1e-9

    def test_match_size_scales_the_update(self):
        """MEAS-002: a 1-0 match and a 64-0 match are not the same evidence."""
        one_game = [{"checkpoint": "ck2", "opponent": "ck1", "games": 1, "wins": 1, "draws": 0}]
        shutout = [{"checkpoint": "ck2", "opponent": "ck1", "games": 64, "wins": 64, "draws": 0}]
        one = recompute_elos(one_game, base_elo=800.0, k_factor=32.0)
        many = recompute_elos(shutout, base_elo=800.0, k_factor=32.0)
        assert one["ck2"] - 800.0 == 16.0
        assert many["ck2"] - 800.0 == 1024.0
        assert many["ck2"] - 800.0 == 64.0 * (one["ck2"] - 800.0)
        assert one["ck1"] == 800.0 - (one["ck2"] - 800.0)
        assert many["ck1"] == 800.0 - (many["ck2"] - 800.0)

    def test_empty_ledger_gives_empty_map(self):
        assert recompute_elos([]) == {}

    def test_self_match_row_is_net_zero(self):
        """Pre-F-1 self-play rows carry no head-to-head information."""
        rows = [{"checkpoint": "ck1", "opponent": "ck1", "games": 10, "wins": 10, "draws": 0}]
        elos = recompute_elos(rows, base_elo=800.0, k_factor=32.0)
        assert elos["ck1"] == 800.0


class TestMetricsWriter:
    def test_write_required_contract_keys(self, tmp_path):
        writer = MetricsWriter(tmp_path / "metrics.json")
        writer.update(elo=812.5, win_rate=0.58, games_played=42, loss=0.031)
        data = json.loads((tmp_path / "metrics.json").read_text(encoding="utf-8"))
        assert data["elo"] == 812.5
        assert data["win_rate"] == 0.58
        assert data["games_played"] == 42
        assert data["loss"] == 0.031

    def test_update_merges_preserving_other_keys(self, tmp_path):
        path = tmp_path / "metrics.json"
        path.write_text(json.dumps({"custom_key": "keep-me", "elo": 700.0}), encoding="utf-8")
        writer = MetricsWriter(path)
        writer.update(elo=850.0, games_played=10)
        data = json.loads(path.read_text(encoding="utf-8"))
        assert data["custom_key"] == "keep-me"
        assert data["elo"] == 850.0

    def test_none_values_retract_stale_metrics(self, tmp_path):
        writer = MetricsWriter(tmp_path / "metrics.json")
        writer.update(elo=800.0, games_played=5)
        writer.update(elo=None)
        data = writer.read()
        assert data["elo"] is None
        assert data["games_played"] == 5

    def test_file_is_valid_json_after_each_write(self, tmp_path):
        """Simulates the backend reading /api/metrics mid-write (atomic replace)."""
        writer = MetricsWriter(tmp_path / "metrics.json")
        for i in range(5):
            writer.update(elo=800.0 + i, games_played=i)
            data = json.loads((tmp_path / "metrics.json").read_text(encoding="utf-8"))
            assert data["games_played"] == i
        assert not (tmp_path / "metrics.tmp").exists()

    def test_per_checkpoint_elo_map_roundtrip(self, tmp_path):
        writer = MetricsWriter(tmp_path / "metrics.json")
        elo_map = {"ck1": 800.0, "ck2": 821.4}
        writer.update(checkpoints=elo_map, champion="ck2", regime="scratch")
        data = json.loads((tmp_path / "metrics.json").read_text(encoding="utf-8"))
        assert data["checkpoints"] == elo_map
        assert data["champion"] == "ck2"


def test_append_skips_identical_duplicate_rows(tmp_path):
    from dataclasses import replace

    from training.ledger import ArenaLedger, LedgerEntry

    ledger = ArenaLedger(tmp_path / "arena.jsonl")
    entry = LedgerEntry(
        run_id="run-1",
        regime="scratch",
        checkpoint="ckpt-1",
        opponent="champ",
        games=10,
        wins=6,
        draws=2,
        losses=2,
        elo=800.0,
        promoted=True,
    )
    ledger.append(entry)
    ledger.append(entry)  # crash-replay duplicate: same match identity
    assert len(ledger.read()) == 1

    # A genuinely different result for the same checkpoint is still a
    # distinct row (the guard must not swallow real matches).
    ledger.append(replace(entry, wins=5, draws=2, losses=3))
    assert len(ledger.read()) == 2


def test_concurrent_ledger_append_and_metrics_updates_are_lossless(tmp_path):
    from concurrent.futures import ThreadPoolExecutor

    ledger_path = tmp_path / "arena-concurrent.jsonl"
    entries = [
        LedgerEntry(
            run_id="r",
            regime="scratch",
            checkpoint=f"ckpt-{i}",
            opponent="champ",
            games=2,
            wins=1,
            draws=1,
            losses=0,
            elo=800.0 + i,
        )
        for i in range(16)
    ]
    with ThreadPoolExecutor(max_workers=8) as pool:
        list(pool.map(lambda e: ArenaLedger(ledger_path).append(e), entries))
    rows = ArenaLedger(ledger_path).read()
    assert len(rows) == 16
    assert {row["checkpoint"] for row in rows} == {e.checkpoint for e in entries}

    metrics_path = tmp_path / "metrics-concurrent.json"
    with ThreadPoolExecutor(max_workers=8) as pool:
        list(
            pool.map(
                lambda i: MetricsWriter(metrics_path).update(**{f"k{i}": i}),
                range(24),
            )
        )
    data = MetricsWriter(metrics_path).read()
    assert all(data.get(f"k{i}") == i for i in range(24))


def test_ledger_records_confirmation_stage_stats(tmp_path):
    ledger = ArenaLedger(tmp_path / "arena.jsonl")
    entry = LedgerEntry(
        run_id="run-1",
        regime="scratch",
        checkpoint="ckpt-2",
        opponent="ckpt-1",
        games=16,
        wins=9,
        draws=3,
        losses=4,
        elo=None,
        promoted=True,
        confirm_games=8,
        confirm_wins=6,
        confirm_draws=1,
        confirm_losses=1,
        openings=["fen-a", "fen-b"],
        confirm_openings=["fen-c"],
    )
    ledger.append(entry)
    row = ledger.read()[0]
    assert (
        row["confirm_games"],
        row["confirm_wins"],
        row["confirm_draws"],
        row["confirm_losses"],
    ) == (8, 6, 1, 1)
    assert row["openings"] == ["fen-a", "fen-b"]
    assert row["confirm_openings"] == ["fen-c"]
    # Legacy rows without confirmation fields are still valid.
    legacy = ArenaLedger(tmp_path / "legacy.jsonl")
    legacy.path.write_text(
        json.dumps({
            "run_id": "r", "regime": "scratch", "checkpoint": "ck", "opponent": "x",
            "games": 2, "wins": 1, "draws": 0, "losses": 1, "promoted": False,
        }) + "\n",
        encoding="utf-8",
    )
    legacy.append(LedgerEntry(
        run_id="r", regime="scratch", checkpoint="ck", opponent="x",
        games=2, wins=1, draws=0, losses=1, elo=None, promoted=False,
    ))
    assert len(legacy.read()) == 1


def test_promote_script_ignores_existing_equivalent_ledger_match():
    import importlib.util

    script = pathlib.Path(__file__).resolve().parent.parent / "scripts" / "promote_from_match.py"
    spec = importlib.util.spec_from_file_location("promote_from_match_under_test", script)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    entry = LedgerEntry(
        run_id="night",
        regime="scratch",
        checkpoint="ckpt-new",
        opponent="ckpt-old",
        games=8,
        wins=6,
        draws=1,
        losses=1,
        elo=None,
        promoted=True,
    )
    row = entry.to_dict()
    assert module._same_ledger_match(row, entry)
    row["promoted"] = False
    assert module._same_ledger_match(row, entry)
    row["wins"] = 5
    assert not module._same_ledger_match(row, entry)
