"""Focused regressions for backend review round 10 findings."""
from __future__ import annotations

import asyncio
import hashlib
import json
import math
import threading
import time
from contextlib import suppress
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import chess
import pytest
from fastapi.testclient import TestClient

import server.ws as ws_mod
from server import arena, config, db, engine, model_registry, model_server
from server import main as main_mod
from server.api import analyze, train
from server.ws import Hub


def _ref(model_id: str, source: str, tag: str) -> model_registry.ModelRef:
    return model_registry.ModelRef(
        model_id=model_id,
        source=source,  # type: ignore[arg-type]
        checkpoint_path=Path(f"/tmp/{tag}.pt"),
        tag=tag,
        elo=800.0,
        regime="scratch",
    )


def _champion(ref: model_registry.ModelRef) -> model_server.Champion:
    return model_server.Champion(
        model=object(),
        evaluator=object(),
        device=SimpleNamespace(type="cpu"),
        tag=ref.tag,
        elo=ref.elo,
        regime=ref.regime,
        mtime=ref.mtime,
        model_id=ref.model_id,
        source=ref.source,
    )


def _legacy_pointer(
    runs: Path, regime: str, tag: str, *, payload: bytes = b"weights"
) -> Path:
    ckpt = runs / regime / "checkpoints" / f"{tag}.pt"
    ckpt.parent.mkdir(parents=True, exist_ok=True)
    ckpt.write_bytes(payload)
    pointer = runs / regime / "champion.json"
    pointer.write_text(
        json.dumps({"tag": tag, "checkpoint_path": str(ckpt), "elo": 700.0}),
        encoding="utf-8",
    )
    return pointer


# -- finding 1: finished-game opponent turn / repetition history --------------


def test_human_mating_move_does_not_append_opponent_reply():
    session = engine.Session(
        id="mate", kind="play", orientation="white", opponent="fool"
    )
    session.board = chess.Board("6k1/5ppp/8/8/8/8/5PPP/R5K1 w - - 0 1")

    async def scenario() -> str:
        return await engine.player_move(session, "a1", "a8", None)

    san = asyncio.run(scenario())
    assert san == "Ra8#"
    assert session.status == "finished"
    assert session.winner == "white"
    assert len(session.sans) == 1
    assert len(session.board.move_stack) == 1


def test_opponent_turn_snapshot_preserves_repetition_history():
    engine.reset_for_tests()
    session = engine.Session(
        id="rep", kind="play", orientation="white", opponent="fool"
    )
    for uci in ("g1f3", "g8f6", "f3g1", "f6g8") * 2:
        session.board.push(chess.Move.from_uci(uci))
    assert session.board.is_game_over(claim_draw=True)

    async def scenario() -> None:
        await engine._opponent_turn(session)

    try:
        asyncio.run(scenario())
    finally:
        engine.reset_for_tests()
    assert len(session.board.move_stack) == 8
    assert session.sans == []


# -- finding 2: pinned legacy resolution / explicit pin failure ----------------


def test_pinned_legacy_resolves_after_pointer_moves(tmp_path: Path):
    runs = tmp_path / "runs"
    _legacy_pointer(runs, "scratch", "old", payload=b"old-weights")
    old_ref = model_registry.resolve_legacy_model(runs, repo_root=tmp_path)
    assert old_ref is not None
    _legacy_pointer(runs, "scratch", "new", payload=b"new-weights")
    newest = model_registry.resolve_legacy_model(runs, repo_root=tmp_path)
    assert newest is not None and newest.tag == "new"

    pinned = model_registry.resolve_model_by_id(
        old_ref.model_id,
        tmp_path / "artifacts",
        runs,
        repo_root=tmp_path,
    )
    assert pinned is not None
    assert pinned.model_id == old_ref.model_id
    assert pinned.tag == "old"
    assert pinned.checkpoint_path == old_ref.checkpoint_path


def test_champion_for_session_fails_explicitly_for_missing_pin(monkeypatch):
    server = model_server.ModelServer()
    current = _champion(_ref("a" * 64, "manifest", "current"))
    monkeypatch.setattr(server, "for_model", lambda model_id: None)
    monkeypatch.setattr(server, "current", lambda model_id=None: current)
    session = SimpleNamespace(model_id="legacy:scratch:old:" + "0" * 16)
    with pytest.raises(RuntimeError, match="pinned model unavailable"):
        server.champion_for_session(session)


def test_pinned_broken_manifest_fallback_does_not_follow_newer_legacy(monkeypatch):
    broken = _ref("a" * 64, "manifest", "broken")
    old = _ref("legacy:scratch:old:" + "1" * 16, "legacy", "old")
    new = _ref("legacy:scratch:new:" + "2" * 16, "legacy", "new")
    legacy_refs = {"current": [old]}
    loads: list[str] = []

    def fake_load(ref: model_registry.ModelRef) -> model_server.Champion:
        loads.append(ref.model_id)
        if ref.source == "manifest":
            raise ValueError("broken bundle")
        return _champion(ref)

    monkeypatch.setattr(model_server, "_load_ref", fake_load)
    monkeypatch.setattr(model_server, "registry_resolve_model", lambda *a, **k: broken)
    monkeypatch.setattr(
        model_server, "resolve_legacy_models", lambda *a, **k: legacy_refs["current"]
    )

    server = model_server.ModelServer()
    first = server.current()
    assert first is not None and first.tag == "old"
    legacy_refs["current"] = [new]

    pinned = server.for_model(broken.model_id)
    assert pinned is not None and pinned.tag == "old"
    assert new.model_id not in loads

    with server._mutex:
        server._champions.clear()
    again = server.for_model(broken.model_id)
    assert again is not None and again.tag == "old"
    assert new.model_id not in loads
    assert loads.count(old.model_id) == 2


# -- finding 3: shutdown generation guard --------------------------------------


def test_legacy_fallback_generation_guard_blocks_late_cache_write(monkeypatch):
    broken = _ref("a" * 64, "manifest", "broken")
    legacy = _ref("legacy:scratch:old:" + "3" * 16, "legacy", "old")
    server = model_server.ModelServer()
    gen = server._snapshot_generation()

    def legacy_models() -> list[model_registry.ModelRef]:
        server.shutdown()
        return [legacy]

    monkeypatch.setattr(server, "_legacy_models", legacy_models)
    assert server._legacy_fallback(broken, cause=ValueError("broken"), gen=gen) is None
    with server._mutex:
        assert not server._refs
        assert not server._champions


def test_current_shutdown_during_resolution_does_not_register_ref(monkeypatch):
    manifest = _ref("c" * 64, "manifest", "race")
    server = model_server.ModelServer()

    def resolve(*args: Any, **kwargs: Any) -> model_registry.ModelRef:
        server.shutdown()
        return manifest

    monkeypatch.setattr(model_server, "registry_resolve_model", resolve)
    monkeypatch.setattr(model_server, "resolve_legacy_models", lambda *a, **k: [])
    assert server.current() is None
    with server._mutex:
        assert not server._refs
        assert not server._champions


# -- finding 6: keep-previous serving signature refresh ------------------------


def test_broken_manifest_keep_previous_refreshes_serving_signature(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
):
    monkeypatch.setattr(config, "ARTIFACTS_DIR", tmp_path / "artifacts")
    manifest_a = _ref("a" * 64, "manifest", "A")
    manifest_b = _ref("b" * 64, "manifest", "B")
    current_ref = {"ref": manifest_a}

    def fake_load(ref: model_registry.ModelRef) -> model_server.Champion:
        if ref.model_id == manifest_b.model_id:
            raise ValueError("broken bundle")
        return _champion(ref)

    monkeypatch.setattr(model_server, "_load_ref", fake_load)
    monkeypatch.setattr(
        model_server, "registry_resolve_model", lambda *a, **k: current_ref["ref"]
    )
    monkeypatch.setattr(model_server, "resolve_legacy_models", lambda *a, **k: [])
    channel = tmp_path / "artifacts" / "channels" / "champion"
    channel.parent.mkdir(parents=True, exist_ok=True)
    channel.write_text(manifest_a.model_id, encoding="utf-8")

    server = model_server.ModelServer()
    first = server.current()
    assert first is not None and first.tag == "A"
    assert server.cached_champion_token() == f"fool={manifest_a.model_id}"

    current_ref["ref"] = manifest_b
    channel.write_text(manifest_b.model_id, encoding="utf-8")
    assert server.cached_champion_token() is None

    kept = server.current()
    assert kept is not None and kept.tag == "A"
    assert server.cached_champion_token() == f"fool={manifest_a.model_id}"

    channel.write_text("0" * 64, encoding="utf-8")
    assert server.cached_champion_token() is None


def test_channel_removed_keep_previous_refreshes_serving_signature(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
):
    monkeypatch.setattr(config, "ARTIFACTS_DIR", tmp_path / "artifacts")
    manifest_a = _ref("a" * 64, "manifest", "A")
    channel = tmp_path / "artifacts" / "channels" / "champion"
    channel.parent.mkdir(parents=True, exist_ok=True)
    channel.write_text(manifest_a.model_id, encoding="utf-8")
    monkeypatch.setattr(model_server, "_load_ref", lambda ref: _champion(ref))
    monkeypatch.setattr(
        model_server,
        "registry_resolve_model",
        lambda *a, **k: manifest_a if channel.exists() else None,
    )
    monkeypatch.setattr(model_server, "resolve_legacy_models", lambda *a, **k: [])

    server = model_server.ModelServer()
    first = server.current()
    assert first is not None and first.tag == "A"
    assert server.cached_champion_token() == f"fool={manifest_a.model_id}"

    channel.unlink()
    assert server.cached_champion_token() is None
    kept = server.current()
    assert kept is not None and kept.tag == "A"
    assert server.cached_champion_token() == f"fool={manifest_a.model_id}"

    channel.write_text(manifest_a.model_id, encoding="utf-8")
    assert server.cached_champion_token() is None


# -- finding 7: metadata hardening ---------------------------------------------


def test_corrupt_channel_pointer_degrades_to_none(tmp_path: Path):
    root = tmp_path / "root"
    channels = root / "channels"
    channels.mkdir(parents=True)
    (channels / "champion").write_bytes(b"\xff\xfe\x00not-utf8")
    assert model_registry.resolve_manifest_model(root) is None
    (channels / "champion").write_text("[" * 5000, encoding="utf-8")
    assert model_registry.resolve_manifest_model(root) is None
    (channels / "champion").write_text("../evil", encoding="utf-8")
    assert model_registry.resolve_manifest_model(root) is None


@pytest.mark.parametrize("bad_ts", [float("nan"), float("inf"), float("-inf")])
def test_onnx_nonfinite_exported_at_is_clamped(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, bad_ts: float
):
    models = tmp_path / "onnx"
    models.mkdir()
    onnx = models / "model-1.onnx"
    onnx.write_bytes(b"bytes")
    payload = {
        "weight_version": 1,
        "path": onnx.name,
        "sha256": hashlib.sha256(b"bytes").hexdigest(),
        "exported_at": bad_ts,
    }
    (models / "latest.json").write_text(json.dumps(payload), encoding="utf-8")
    ref = model_registry.resolve_onnx_export(models)
    assert ref is not None and ref.exported_at == 0.0

    monkeypatch.setattr(config, "ONNX_MODELS_DIR", models)
    monkeypatch.setattr(config, "RUNS_DIR", tmp_path / "runs")
    monkeypatch.setattr(config, "ARTIFACTS_DIR", tmp_path / "artifacts")
    entries = train._checkpoints()
    assert entries and math.isfinite(entries[0]["updated_at"])


def test_arena_last_arena_ts_ignores_nonfinite(tmp_path: Path):
    ledger = tmp_path / "arena.jsonl"
    base = {
        "regime": "scratch",
        "checkpoint": "a",
        "opponent": "none",
        "games": 0,
        "wins": 0,
        "draws": 0,
        "elo": 800.0,
    }
    rows = [
        {**base, "ts": float("nan")},
        {**base, "ts": float("inf")},
        {**base, "ts": 123.5},
    ]
    ledger.write_text(
        "\n".join(json.dumps(row) for row in rows) + "\n", encoding="utf-8"
    )
    arena.reset_cache()
    try:
        assert arena.last_arena_ts(ledger) == pytest.approx(123.5)
    finally:
        arena.reset_cache()


# -- finding 4: bounded WS teardown --------------------------------------------


class _CancelResistantSocket:
    """Send hangs and ignores cancellation (wedged-transport stand-in)."""

    def __init__(self) -> None:
        self.started = asyncio.Event()
        self.release = asyncio.Event()
        self.closed: list[int] = []
        self.transport_closed: list[int] = []

    async def send_json(self, message: dict) -> None:
        self.started.set()
        while not self.release.is_set():
            try:
                await self.release.wait()
            except asyncio.CancelledError:
                continue

    async def close(self, code: int = 1000) -> None:
        self.closed.append(code)

    async def _send(self, message: dict) -> None:
        self.transport_closed.append(int(message.get("code", 0)))


def test_unsubscribe_bounds_wedged_pump(monkeypatch: pytest.MonkeyPatch):
    monkeypatch.setattr(ws_mod, "OVERFLOW_CLOSE_TIMEOUT_SECONDS", 0.05)

    async def scenario() -> None:
        hub = Hub()
        sock = _CancelResistantSocket()
        await hub.subscribe("train", sock)
        sub = next(iter(hub._subs["train"].values()))
        assert sub.task is not None
        await hub.send("train", "log", {"message": "stuck"})
        await asyncio.wait_for(sock.started.wait(), timeout=1.0)
        started = time.perf_counter()
        await hub.unsubscribe("train", sock)
        elapsed = time.perf_counter() - started
        assert elapsed < 1.0
        assert sock.closed == [ws_mod.OVERFLOW_CLOSE_CODE]
        assert hub.subscriber_count("train") == 0
        sock.release.set()
        for _ in range(3):
            await asyncio.sleep(0)
        sub.task.cancel()
        with suppress(asyncio.CancelledError):
            await sub.task

    asyncio.run(scenario())


def test_revoke_topic_bounds_wedged_pump(monkeypatch: pytest.MonkeyPatch):
    monkeypatch.setattr(ws_mod, "OVERFLOW_CLOSE_TIMEOUT_SECONDS", 0.05)

    async def scenario() -> None:
        hub = Hub()
        sock = _CancelResistantSocket()
        await hub.subscribe_snapshot("game:g1", sock, "state", {})
        sub = next(iter(hub._subs["game:g1"].values()))
        assert sub.task is not None
        await asyncio.wait_for(sock.started.wait(), timeout=1.0)
        started = time.perf_counter()
        count = await hub.revoke_topic("game:g1")
        elapsed = time.perf_counter() - started
        assert count == 1
        assert elapsed < 1.0
        assert sock.closed == [1008]
        sock.release.set()
        for _ in range(3):
            await asyncio.sleep(0)
        sub.task.cancel()
        with suppress(asyncio.CancelledError):
            await sub.task

    asyncio.run(scenario())


# -- finding 5: analyze request bounds -----------------------------------------


@pytest.fixture()
def api_client(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Any:
    monkeypatch.setattr(config, "DB_PATH", tmp_path / "r10.db")
    monkeypatch.setattr(config, "RUNS_DIR", tmp_path / "runs")
    monkeypatch.setattr(config, "ARTIFACTS_DIR", tmp_path / "artifacts")
    (tmp_path / "runs").mkdir()
    db.reset_for_tests()
    engine.reset_for_tests()
    model_server.reset_for_tests()
    analyze.reset_for_tests()
    with TestClient(main_mod.create_app()) as client:
        yield client
    analyze.reset_for_tests()
    model_server.reset_for_tests()


def test_analyze_input_bounds_and_no_input_echo(api_client: TestClient):
    bad = "not a fen " + "z" * 100
    response = api_client.post("/api/analyze", json={"fen": bad})
    assert response.status_code == 422
    assert response.json()["detail"].startswith("invalid fen:")
    assert bad not in response.text

    oversized_fen = "a" * (analyze.MAX_FEN_LENGTH + 1)
    response = api_client.post("/api/analyze", json={"fen": oversized_fen})
    assert response.status_code == 422
    assert oversized_fen not in response.text

    response = api_client.post(
        "/api/analyze",
        json={
            "fen": chess.STARTING_FEN,
            "engines": ["fool", "stockfish", "fool"],
        },
    )
    assert response.status_code == 422

    huge_body = (
        b'{"fen":"'
        + b"x" * (main_mod.MAX_REQUEST_BODY_BYTES + 100)
        + b'"}'
    )
    response = api_client.post(
        "/api/analyze",
        content=huge_body,
        headers={"Content-Type": "application/json"},
    )
    assert response.status_code == 413
    assert "request body too large" in response.json()["detail"]


# -- findings 8/9: shutdown isolation + opponent executor ----------------------


def test_opponent_executor_shutdown_detaches_and_resets():
    engine.reset_for_tests()
    executor = engine._opponent_executor()
    assert executor is engine._opponent_executor()
    ran = threading.Event()
    executor.submit(ran.set)
    assert ran.wait(2.0)
    try:
        asyncio.run(engine.shutdown_opponent_executor(timeout=1.0))
        assert engine._opponent_executor_instance is None
        fresh = engine._opponent_executor()
        assert fresh is not executor
    finally:
        engine.reset_for_tests()
    assert engine._opponent_executor_instance is None


def test_opponent_move_sync_observes_closing_flag():
    engine.reset_for_tests()
    session = engine.Session(id="close", kind="play", orientation="white", opponent="nn")
    try:
        engine._opponents_closing.set()
        assert engine._opponent_move_sync(session) is None
    finally:
        engine.reset_for_tests()


def test_stoppable_evaluator_aborts_on_closing():
    stop_event = threading.Event()
    inner = SimpleNamespace(
        evaluate=lambda boards: ([], []),
        encoder_version=2,
        requires_move_stack=True,
    )
    wrapped = model_server._StoppableEvaluator(inner, stop_event)
    assert wrapped.encoder_version == 2
    assert wrapped.requires_move_stack is True
    assert wrapped.evaluate([]) == ([], [])
    stop_event.set()
    with pytest.raises(RuntimeError, match="shutdown"):
        wrapped.evaluate([])


def test_lifespan_shutdown_cancellation_still_cleans_up(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    monkeypatch.setattr(config, "DB_PATH", tmp_path / "life.db")
    monkeypatch.setattr(config, "RUNS_DIR", tmp_path / "runs")
    monkeypatch.setattr(config, "ARTIFACTS_DIR", tmp_path / "artifacts")
    monkeypatch.setattr(config, "ARENA_LEDGER_PATH", tmp_path / "arena.jsonl")
    monkeypatch.setattr(config, "METRICS_PATH", tmp_path / "metrics.json")
    db.reset_for_tests()
    engine.reset_for_tests()
    model_server.reset_for_tests()
    analyze.reset_for_tests()
    calls: list[str] = []

    async def cancelled_engines() -> int:
        calls.append("engines")
        raise asyncio.CancelledError()

    async def fake_opponent_shutdown(*args: Any, **kwargs: Any) -> bool:
        calls.append("opponent")
        return False

    async def fake_analyze_shutdown() -> bool:
        calls.append("analyze")
        return False

    def fake_model_shutdown() -> None:
        calls.append("model")

    monkeypatch.setattr(engine, "shutdown_engines", cancelled_engines)
    monkeypatch.setattr(
        engine, "shutdown_opponent_executor", fake_opponent_shutdown
    )
    monkeypatch.setattr(analyze, "shutdown", fake_analyze_shutdown)
    monkeypatch.setattr(model_server, "shutdown", fake_model_shutdown)

    async def scenario() -> None:
        cm = main_mod.lifespan(main_mod.FastAPI())
        await cm.__aenter__()
        with pytest.raises(asyncio.CancelledError):
            await cm.__aexit__(None, None, None)

    asyncio.run(scenario())
    assert calls == ["engines", "opponent", "analyze", "model"]