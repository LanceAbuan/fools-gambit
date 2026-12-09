"""Neural opponent "nn" (FS-1): champion loading, 503 path, full turn, reload, shutdown.

Tiny random GambitNet checkpoints are generated at test time (TINY preset →
tmp runs dir) — no fixture files. Device-dependent assertions stay
device-agnostic (cuda when available, else cpu).
"""
from __future__ import annotations

import json
import logging
import os
import time
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import chess
import pytest
from fastapi.testclient import TestClient

from server import config, db, engine, model_server
from server.main import create_app


def _write_champion(
    runs_dir: Path,
    tag: str = "tiny-0001",
    seed: int = 0,
    regime: str = "scratch",
    elo: float | None = 800.0,
) -> Path:
    """Save a tiny random GambitNet checkpoint + champion pointer; returns the .pt path."""
    import torch

    from training.model import MODEL_TINY, GambitNet

    regime_dir = runs_dir / regime
    ckpt_dir = regime_dir / "testrun" / "checkpoints"
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    torch.manual_seed(seed)
    model = GambitNet(MODEL_TINY)
    ckpt = ckpt_dir / f"{tag}.pt"
    torch.save(
        {
            "model_state": model.state_dict(),
            "config": MODEL_TINY.to_dict(),
            "tag": tag,
            "regime": "scratch",
            "run_id": "testrun",
            "step": 1,
            "games": 0,
            "ts": time.time(),
        },
        ckpt,
    )
    regime_dir.joinpath("champion.json").write_text(
        json.dumps(
            {
                "tag": tag,
                "checkpoint_path": str(ckpt),
                "elo": elo,
                "run_id": "testrun",
                "model_config": MODEL_TINY.to_dict(),
                "updated_at": time.time(),
            }
        ),
        encoding="utf-8",
    )
    return ckpt


def _future_mtime(pointer: Path) -> None:
    """Push a pointer's mtime past the current champion's (reload trigger)."""
    future = time.time() + 10
    os.utime(pointer, (future, future))


@pytest.fixture()
def client(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Any:
    monkeypatch.setattr(config, "DB_PATH", tmp_path / "nn.db")
    monkeypatch.setattr(config, "RUNS_DIR", tmp_path / "runs")
    monkeypatch.setattr(config, "ARTIFACTS_DIR", tmp_path / "artifacts")
    (tmp_path / "runs").mkdir()
    db.reset_for_tests()
    engine.reset_for_tests()
    model_server.reset_for_tests()
    with TestClient(create_app()) as c:
        yield c
    model_server.reset_for_tests()


def test_sims_ladder_matches_spec():
    """wandering/curious/enlightened map onto the FS-1 sims (32/96/256), ascending."""
    assert set(model_server.NN_SIMS) == {"wandering", "curious", "enlightened"}
    sims = list(model_server.NN_SIMS.values())
    assert sims == sorted(sims) == [32, 96, 256]
    assert model_server.NN_SIMS["curious"] == 96


def test_null_elo_defaults_to_base(client: TestClient, tmp_path: Path):
    """A champion.json with `elo: null` loads at the 800 base instead of crashing."""
    _write_champion(tmp_path / "runs", elo=None)
    champion = model_server.current()
    assert champion is not None
    assert champion.elo == pytest.approx(800.0)


def test_zero_elo_is_preserved(client: TestClient, tmp_path: Path):
    """A real 0.0 Elo is a value, not a missing field."""
    _write_champion(tmp_path / "runs", elo=0.0)
    champion = model_server.current()
    assert champion is not None
    assert champion.elo == 0.0


def test_no_champion_503(client: TestClient):
    r = client.post("/api/play/new", json={"color": "white", "opponent": "nn"})
    assert r.status_code == 503
    assert "no trained model yet" in r.json()["detail"]


def test_full_turn_returns_legal_nn_reply(client: TestClient, tmp_path: Path):
    _write_champion(tmp_path / "runs")
    body = client.post("/api/play/new", json={"color": "white", "opponent": "nn"}).json()
    assert model_server.loaded() is None  # lazy: pointer checked at create, model loads on move

    started = time.monotonic()
    r = client.post(f"/api/play/{body['game_id']}/move", json={"from": "e2", "to": "e4"})
    elapsed = time.monotonic() - started
    assert r.status_code == 200, r.text
    snap = r.json()
    assert snap["moves"][0] == "e4"
    assert len(snap["moves"]) == 2  # the NN replied to a legal position
    assert model_server.loaded() is not None  # lazy-loaded on first use

    # The reply must be a real legal chess move replaying to the reported fen.
    session = engine.get_session(body["game_id"])
    board = chess.Board()
    for uci in session.ucis:
        board.push_uci(uci)
    assert board.fen() == snap["fen"]
    # Perf gate is recorded separately (bench: ~450ms/move at curious on CUDA);
    # here we only guard against a pathological hang — desktop GPU load (games,
    # browsers) legitimately pushes wall-clock latency around.
    assert elapsed < 30.0, f"NN reply took {elapsed:.2f}s (hang guard)"


def test_nn_opens_when_human_is_black(client: TestClient, tmp_path: Path):
    _write_champion(tmp_path / "runs")
    body = client.post("/api/play/new", json={"color": "black", "opponent": "nn"}).json()
    state = client.get(f"/api/play/{body['game_id']}").json()
    assert len(state["moves"]) == 1  # the NN opened as White


def test_pinned_session_keeps_model_across_champion_publish(
    client: TestClient, tmp_path: Path
):
    """ENG-8 pinning contract: a live game keeps the model it started with even
    when a newer champion is published mid-game; only new games follow the
    channel. (Supersedes the old mid-game reload-on-mtime behavior.)"""
    runs = tmp_path / "runs"
    _write_champion(runs, tag="tiny-0001", seed=0, regime="scratch")
    body = client.post("/api/play/new", json={"color": "white", "opponent": "nn"}).json()
    client.post(f"/api/play/{body['game_id']}/move", json={"from": "e2", "to": "e4"})
    assert model_server.loaded() is not None
    assert model_server.loaded().tag == "tiny-0001"
    pinned_id = engine.get_session(body["game_id"]).model_id
    assert pinned_id  # the session was created with an explicit model pin

    # A newer champion is published in a *different* regime, so both pointers
    # stay valid and the pinned legacy id remains resolvable from disk.
    _write_champion(runs, tag="tiny-0002", seed=1, regime="finetune")
    _future_mtime(runs / "finetune" / "champion.json")

    # Mid-game move: still the pinned model, not the new champion.
    r = client.post(f"/api/play/{body['game_id']}/move", json={"from": "d2", "to": "d4"})
    assert r.status_code == 200
    assert model_server.loaded() is not None
    assert model_server.loaded().tag == "tiny-0001"
    assert engine.get_session(body["game_id"]).model_id == pinned_id

    # The pin survives persistence: the restore path re-derives the same identity.
    row, ucis = db.restore_one(body["game_id"])
    assert row is not None
    restored = engine._session_from_row(row, ucis)
    assert restored is not None and restored.model_id == pinned_id

    # A fresh server (restart simulation) can still resolve the pinned id.
    fresh = model_server.ModelServer()
    ref = fresh.resolve_model_by_id(pinned_id)
    assert ref is not None and ref.tag == "tiny-0001"

    # Only a *new* game picks up the newly published champion.
    body2 = client.post("/api/play/new", json={"color": "white", "opponent": "nn"}).json()
    r2 = client.post(f"/api/play/{body2['game_id']}/move", json={"from": "e2", "to": "e4"})
    assert r2.status_code == 200
    assert model_server.loaded() is not None
    assert model_server.loaded().tag == "tiny-0002"
    assert engine.get_session(body2["game_id"]).model_id != pinned_id


def test_device_cleanup_on_shutdown(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    monkeypatch.setattr(config, "DB_PATH", tmp_path / "nn-shutdown.db")
    monkeypatch.setattr(config, "RUNS_DIR", tmp_path / "runs")
    monkeypatch.setattr(config, "ARTIFACTS_DIR", tmp_path / "artifacts")
    (tmp_path / "runs").mkdir()
    db.reset_for_tests()
    engine.reset_for_tests()
    model_server.reset_for_tests()
    _write_champion(tmp_path / "runs")
    with TestClient(create_app()) as client:
        body = client.post("/api/play/new", json={"color": "white", "opponent": "nn"}).json()
        client.post(f"/api/play/{body['game_id']}/move", json={"from": "e2", "to": "e4"})
        assert model_server.loaded() is not None
        assert model_server.loaded().device.type in ("cuda", "cpu")
    assert model_server.loaded() is None  # lifespan shutdown released the model


def test_resolve_prefers_newest_pointer(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    """Multiple regimes: the newest valid champion.json wins."""
    monkeypatch.setattr(config, "RUNS_DIR", tmp_path)
    _write_champion(tmp_path, tag="scr", seed=0, regime="scratch")
    older = model_server.resolve_champion()
    assert older is not None
    assert older[0].parent.name == "scratch"
    time.sleep(0.01)
    _write_champion(tmp_path, tag="ft", seed=1, regime="finetune")
    newest = model_server.resolve_champion()
    assert newest is not None
    assert newest[0].parent.name == "finetune"
    assert newest[1] > older[1]

def test_shutdown_does_not_delete_frozen_champion_fields(
    caplog: pytest.LogCaptureFixture,
) -> None:
    """Champion is a frozen dataclass: shutdown drops the snapshot, not fields."""
    server = model_server.ModelServer()
    server._champion = model_server.Champion(
        model=object(),
        evaluator=object(),
        device=SimpleNamespace(type="cpu"),
        tag="frozen-test",
        elo=800.0,
        regime="scratch",
        mtime=0.0,
    )
    with caplog.at_level(logging.INFO, logger="server.model_server"):
        server.shutdown()
    assert server.loaded is None
    assert "champion model released" in caplog.text
    assert "champion cleanup failed" not in caplog.text