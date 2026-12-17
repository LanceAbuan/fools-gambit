"""WS feeds: train-topic telemetry pushes + lobby opponent info (WP-A slice 2)."""
from __future__ import annotations

import threading
import time
from pathlib import Path
from typing import Any

import pytest
from fastapi.testclient import TestClient

from server import config, db, engine, stockfish, telemetry
from server.main import create_app

INTERVAL = 0.2  # test interval; well inside the ~2s push budget


@pytest.fixture()
def client(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Any:
    monkeypatch.setattr(config, "DB_PATH", tmp_path / "feeds.db")
    monkeypatch.setattr(config, "METRICS_PATH", tmp_path / "metrics.json")
    monkeypatch.setattr(telemetry, "INTERVAL_SECONDS", INTERVAL)
    db.reset_for_tests()
    engine.reset_for_tests()
    stockfish.reset_for_tests()
    with TestClient(create_app()) as c:
        yield c


def test_train_feed_pushes_metrics_within_interval(client: TestClient):
    with client.websocket_connect("/ws") as ws:
        ws.send_json({"seq": 1, "type": "subscribe", "topic": "train"})
        first = ws.receive_json()
        assert first["type"] == "metrics"  # subscribe-time snapshot
        assert "games_played" in first["payload"]

        # FS-6: the journal backlog (log frames) may arrive between the snapshot
        # and the next periodic push when data/train_log.jsonl exists — drain
        # any logs while waiting for the metrics push.
        received: dict[str, Any] = {}

        def _recv() -> None:
            while True:
                msg = ws.receive_json()
                if msg.get("type") == "log":
                    continue
                received["msg"] = msg
                return

        watcher = threading.Thread(target=_recv, daemon=True)
        watcher.start()
        watcher.join(timeout=6.0)
        assert not watcher.is_alive(), "no metrics push within interval"
        push = received["msg"]
        assert push["type"] == "metrics"
        assert push["topic"] == "train"
        assert push["seq"] > first["seq"]  # snapshots + feed share one monotonic stream


def test_backlog_frames_marked_replayed(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, client: TestClient
):
    """Addendum: subscribe-replayed backlog log frames carry the additive
    ``replayed: true`` marker; the live tail never does (client drops its
    ts-sniff heuristic)."""
    monkeypatch.setattr(config, "TRAIN_LOG_PATH", tmp_path / "train_log.jsonl")
    monkeypatch.setattr(config, "ARENA_LEDGER_PATH", tmp_path / "arena.jsonl")
    (tmp_path / "train_log.jsonl").write_text(
        '{"kind": "iteration", "iteration": 3, "ts": 1795304473.1}\n', encoding="utf-8"
    )
    with client.websocket_connect("/ws") as ws:
        ws.send_json({"seq": 1, "type": "subscribe", "topic": "train"})
        first = ws.receive_json()
        assert first["type"] == "metrics"  # snapshot precedes the backlog
        for _ in range(10):  # a periodic push may interleave; the backlog is imminent
            frame = ws.receive_json()
            if frame["type"] == "log":
                assert frame["payload"]["replayed"] is True
                assert frame["payload"]["level"] == "info"
                assert "iteration" in frame["payload"]["message"]
                return
        pytest.fail("no replayed backlog log frame arrived")


def test_metrics_snapshot_is_single_flight_on_dedicated_executor(
    monkeypatch: pytest.MonkeyPatch,
):
    import asyncio

    calls: list[str] = []

    def fake_snapshot():
        calls.append(threading.current_thread().name)
        return {"games_played": len(calls)}

    monkeypatch.setattr(telemetry, "metrics_snapshot", fake_snapshot)
    telemetry.reset_metrics_cache()

    async def scenario():
        return await asyncio.gather(
            telemetry.load_metrics_snapshot(),
            telemetry.load_metrics_snapshot(),
        )

    first, second = asyncio.run(scenario())
    assert first == second == {"games_played": 1}
    assert len(calls) == 1
    assert calls[0].startswith("fsg-train-io")


def test_train_feed_idles_without_subscribers(client: TestClient, monkeypatch: pytest.MonkeyPatch):
    calls: list[tuple[str, str]] = []
    original = telemetry.hub.send

    async def _spy(topic: str, mtype: str, payload: dict[str, Any]) -> None:
        calls.append((topic, mtype))
        await original(topic, mtype, payload)

    monkeypatch.setattr(telemetry.hub, "send", _spy)
    time.sleep(INTERVAL * 4)  # several loop ticks with zero train subscribers
    assert calls == []  # the idle guard kept the loop from touching the hub


def test_lobby_payload_includes_opponent_info(client: TestClient):
    r = client.post("/api/play/new", json={"color": "white", "opponent": "fool", "strength": "enlightened"})
    assert r.status_code == 200
    with client.websocket_connect("/ws") as ws:
        ws.send_json({"seq": 1, "type": "subscribe", "topic": "lobby"})
        msg = ws.receive_json()
        assert msg["type"] == "lobby"
        game = msg["payload"]["active_games"][0]
        assert game["game_id"] == r.json()["game_id"]
        assert game["opponent"] == "fool"
        assert game["strength"] == "enlightened"


def test_snapshot_then_feed_share_seq_counter(client: TestClient):
    """Subscribe snapshot consumes a real seq so the stream never repeats a number.

    The hub's counter is process-lifetime (SRV-006), so this test asserts the
    relative advance rather than assuming it is the first test to use the
    topic.
    """
    with client.websocket_connect("/ws") as ws:
        ws.send_json({"seq": 1, "type": "subscribe", "topic": "train"})
        first = ws.receive_json()
        assert isinstance(first["seq"], int) and first["seq"] >= 1
        received: dict[str, Any] = {}

        def _recv() -> None:
            received["msg"] = ws.receive_json()

        watcher = threading.Thread(target=_recv, daemon=True)
        watcher.start()
        watcher.join(timeout=2.0)
        assert not watcher.is_alive()
        assert received["msg"]["seq"] == first["seq"] + 1
