"""Production hardening (FS-9): TTL reaper, static mount of web/dist, POST rate limit."""
from __future__ import annotations

import os
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

import pytest
from fastapi.testclient import TestClient

from server import config, db, engine, model_server, ratelimit, reaper, telemetry
from server.main import create_app

REAP_SCAN = 0.05  # test scan interval (real: 30s)


@pytest.fixture()
def client(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Any:
    monkeypatch.setattr(config, "DB_PATH", tmp_path / "hardening.db")
    monkeypatch.setattr(reaper, "SCAN_INTERVAL_SECONDS", REAP_SCAN)
    db.reset_for_tests()
    engine.reset_for_tests()
    with TestClient(create_app()) as c:
        yield c


def test_lifespan_shutdown_continues_after_failing_step(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    monkeypatch.setattr(config, "DB_PATH", tmp_path / "shutdown-failure.db")
    db.reset_for_tests()
    engine.reset_for_tests()

    async def boom() -> None:
        raise RuntimeError("telemetry stop failed")

    released = {"model": False}
    monkeypatch.setattr(telemetry, "stop", boom)
    monkeypatch.setattr(
        model_server, "shutdown", lambda: released.__setitem__("model", True)
    )
    with TestClient(create_app()):
        pass
    assert released["model"] is True


def test_importing_app_does_not_create_database(tmp_path: Path):
    """Importing ``server.main`` is side-effect free; lifespan owns DB setup."""
    root = Path(__file__).resolve().parents[1]
    db_path = tmp_path / "import-only.db"
    env = dict(os.environ)
    env["FSG_DB"] = str(db_path)
    inherited_pythonpath = env.get("PYTHONPATH")
    env["PYTHONPATH"] = (
        str(root) + os.pathsep + inherited_pythonpath
        if inherited_pythonpath
        else str(root)
    )
    proc = subprocess.run(
        [sys.executable, "-c", "import server.main"],
        cwd=root,
        env=env,
        check=False,
        capture_output=True,
        text=True,
        timeout=120,
    )
    assert proc.returncode == 0, proc.stderr[-2000:]
    assert not db_path.exists()


def test_reaper_auto_resigns_idle_game(client: TestClient, monkeypatch: pytest.MonkeyPatch):
    """A game idle past FSG_GAME_TTL_MIN is finished + persisted + broadcast."""
    monkeypatch.setattr(config, "GAME_TTL_MIN", 0.01)  # minutes -> 0.6s TTL
    gid = client.post("/api/play/new", json={"color": "white", "opponent": "fool"}).json()["game_id"]
    # Backdate past the TTL (real games age by wall clock; tests skip the wait).
    session = engine.get_session(gid)
    session.last_activity = time.time() - 60.0

    deadline = time.time() + 5.0
    while time.time() < deadline:
        snap = client.get(f"/api/play/{gid}").json()
        if snap["status"] == "finished":
            break
        time.sleep(REAP_SCAN)
    snap = client.get(f"/api/play/{gid}").json()
    assert snap["status"] == "finished"
    assert snap["winner"] == "black"  # the human (White) abandoned -> loss
    games = client.get("/api/games", params={"kind": "play"}).json()["games"]
    row = next(g for g in games if g["id"] == gid)
    assert row["status"] == "finished"  # persisted
    assert engine.get_session(gid).reason == "abandoned"


def test_reaper_leaves_active_games_alone(client: TestClient, monkeypatch: pytest.MonkeyPatch):
    monkeypatch.setattr(config, "GAME_TTL_MIN", 30.0)  # default TTL: nothing is expired
    gid = client.post("/api/play/new", json={"color": "white", "opponent": "fool"}).json()["game_id"]
    assert reaper.expired_sessions() == []
    time.sleep(REAP_SCAN * 4)  # a few reaper ticks
    assert client.get(f"/api/play/{gid}").json()["status"] == "active"


def test_expired_sessions_filters_by_status_and_ttl(
    client: TestClient, monkeypatch: pytest.MonkeyPatch
):
    """Only active sessions past the TTL are reaper candidates."""
    monkeypatch.setattr(config, "GAME_TTL_MIN", 30.0)
    gid = client.post("/api/play/new", json={"color": "white", "opponent": "fool"}).json()["game_id"]
    session = engine.get_session(gid)
    assert reaper.expired_sessions() == []  # fresh game is well inside the TTL
    session.last_activity = time.time() - 10_000.0
    assert [s.id for s in reaper.expired_sessions()] == [gid]
    session.status = "finished"
    assert reaper.expired_sessions() == []  # finished games are never re-touched


def test_static_mount_serves_built_client(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    dist = tmp_path / "dist"
    (dist / "assets").mkdir(parents=True)
    (dist / "index.html").write_text(
        '<html><body><div id="app">FOOL-INDEX</div></body></html>', encoding="utf-8"
    )
    (dist / "assets" / "app.js").write_text("console.log('fool')", encoding="utf-8")
    (dist / "build-manifest.json").write_text('{"client": "react"}', encoding="utf-8")
    monkeypatch.setattr(config, "DB_PATH", tmp_path / "static.db")
    monkeypatch.setattr(config, "WEB_DIST", dist)
    db.reset_for_tests()
    engine.reset_for_tests()
    with TestClient(create_app()) as client:
        index = client.get("/")
        assert index.status_code == 200
        assert "FOOL-INDEX" in index.text
        assert client.get("/assets/app.js").status_code == 200
        assert client.get("/api/health").json()["ok"] is True  # API still wins
        # SPA fallback: client-side routes resolve to index.html on hard navigation
        deep = client.get("/play")
        assert deep.status_code == 200
        assert "FOOL-INDEX" in deep.text
        # unknown /api paths 404 as JSON, never masquerade as the SPA
        assert client.get("/api/definitely-not-here").status_code == 404


def test_non_canonical_bundle_is_not_served(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    dist = tmp_path / "dist"
    (dist / "assets").mkdir(parents=True)
    (dist / "index.html").write_text(
        '<html><body><div id="root">REACT-INDEX</div></body></html>', encoding="utf-8"
    )
    monkeypatch.setattr(config, "DB_PATH", tmp_path / "react.db")
    monkeypatch.setattr(config, "WEB_DIST", dist)
    db.reset_for_tests()
    engine.reset_for_tests()
    with TestClient(create_app()) as client:
        assert client.get("/").status_code == 404
        assert client.get("/play").status_code == 404


def test_stale_svelte_manifest_is_not_served(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    dist = tmp_path / "dist"
    (dist / "assets").mkdir(parents=True)
    (dist / "index.html").write_text(
        '<html><body><div id="app">SVELTE-INDEX</div></body></html>', encoding="utf-8"
    )
    (dist / "build-manifest.json").write_text('{"client": "svelte"}', encoding="utf-8")
    monkeypatch.setattr(config, "DB_PATH", tmp_path / "svelte.db")
    monkeypatch.setattr(config, "WEB_DIST", dist)
    db.reset_for_tests()
    engine.reset_for_tests()
    with TestClient(create_app()) as client:
        assert client.get("/").status_code == 404
        assert client.get("/play").status_code == 404


def test_no_static_mount_when_dist_missing(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    monkeypatch.setattr(config, "DB_PATH", tmp_path / "nostatic.db")
    monkeypatch.setattr(config, "WEB_DIST", tmp_path / "missing-dist")
    db.reset_for_tests()
    engine.reset_for_tests()
    with TestClient(create_app()) as client:
        assert client.get("/api/health").json()["ok"] is True
        assert client.get("/").status_code == 404  # nothing mounted at /


def test_post_rate_limit_429(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    monkeypatch.setattr(config, "DB_PATH", tmp_path / "ratelimit.db")
    monkeypatch.setattr(config, "WEB_DIST", tmp_path / "missing-dist")
    monkeypatch.setattr(config, "RATE_LIMIT_CAPACITY", 2)
    monkeypatch.setattr(config, "RATE_LIMIT_REFILL", 0.0001)  # effectively no refill
    db.reset_for_tests()
    engine.reset_for_tests()
    with TestClient(create_app()) as client:
        assert client.post("/api/play/new", json={"color": "white"}).status_code == 200
        assert client.post("/api/play/new", json={"color": "white"}).status_code == 200
        limited = client.post("/api/play/new", json={"color": "white"})
        assert limited.status_code == 429
        assert limited.json()["detail"] == "rate limit exceeded"
        retry_after = limited.headers.get("Retry-After")
        assert retry_after is not None
        assert int(retry_after) >= 1
        for _ in range(5):  # GETs are never limited
            assert client.get("/api/health").status_code == 200


def test_rate_limit_bucket_map_has_hard_cap_and_evicts_oldest(
    monkeypatch: pytest.MonkeyPatch,
):
    """A flood of distinct, non-idle buckets cannot grow the map past the cap."""

    async def noop_app(scope: Any, receive: Any, send: Any) -> None:
        return None

    monkeypatch.setattr(ratelimit, "_MAX_BUCKETS", 2)
    limiter = ratelimit.TokenBucketRateLimit(noop_app)
    now = time.monotonic()
    limiter._buckets = {
        "oldest": (0.0, now - 30.0),
        "newer": (0.0, now - 10.0),
    }

    assert limiter._take("fresh")

    assert len(limiter._buckets) == 2
    assert set(limiter._buckets) == {"newer", "fresh"}


def test_rate_limit_refills_over_time(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    monkeypatch.setattr(config, "DB_PATH", tmp_path / "ratelimit2.db")
    monkeypatch.setattr(config, "WEB_DIST", tmp_path / "missing-dist")
    monkeypatch.setattr(config, "RATE_LIMIT_CAPACITY", 1)
    monkeypatch.setattr(config, "RATE_LIMIT_REFILL", 1000.0)  # full refill ~instantly
    db.reset_for_tests()
    engine.reset_for_tests()
    with TestClient(create_app()) as client:
        for _ in range(5):  # the bucket keeps refilling to capacity between posts
            r = client.post("/api/play/new", json={"color": "white"})
            assert r.status_code == 200
            time.sleep(0.01)
