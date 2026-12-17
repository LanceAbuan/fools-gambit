"""OPS-001: atomic trainer heartbeat used by the watchdog."""
from __future__ import annotations

import json
import threading
from dataclasses import replace

from training.heartbeat import heartbeat_age_seconds, read_heartbeat, write_heartbeat


def test_heartbeat_roundtrip_and_atomic_replace(tmp_path):
    path = tmp_path / "trainer_heartbeat.json"
    first = write_heartbeat(
        path,
        run_id="run-1",
        stage="collect",
        iteration=2,
        step=10,
        games=20,
        extra={"collected": 4},
    )
    assert first["stage"] == "collect"
    assert read_heartbeat(path) == first
    assert not path.with_name(path.name + ".tmp").exists()

    second = write_heartbeat(path, run_id="run-1", stage="gate", iteration=3)
    assert second["stage"] == "gate"
    assert read_heartbeat(path) == second
    # The replacement is a complete JSON document, not an appended fragment.
    assert json.loads(path.read_text(encoding="utf-8"))["iteration"] == 3


def test_heartbeat_missing_and_age(tmp_path):
    path = tmp_path / "missing.json"
    assert read_heartbeat(path) is None
    assert heartbeat_age_seconds(None) == float("inf")

    payload = write_heartbeat(path, run_id="r", stage="train", iteration=1)
    assert heartbeat_age_seconds(payload, now=payload["ts"] + 5.0) == 5.0
    assert heartbeat_age_seconds({"ts": "not-a-number"}) == float("inf")


def test_heartbeat_payload_separates_progress_from_wall_clock(tmp_path, monkeypatch):
    """Background refreshes must carry the last real progress timestamp."""
    from training import pipeline

    monkeypatch.setattr(pipeline, "HEARTBEAT_INTERVAL_SECONDS", 0.001)
    seen: list[dict] = []
    real_write = pipeline.write_heartbeat

    def spy(*args, **kwargs):
        payload = real_write(*args, **kwargs)
        seen.append(payload)
        return payload

    monkeypatch.setattr(pipeline, "write_heartbeat", spy)
    profile = replace(
        pipeline.SMOKE_PROFILE,
        iterations=1,
        games_per_iteration=1,
        train_steps=2,
    )
    pipeline.run_training(
        profile,
        run_id="hb-progress",
        base_dir=tmp_path / "runs",
        data_dir=tmp_path / "data",
    )
    background = [
        p for p in seen if p.get("stage") in ("collect", "train", "eval")
    ]
    assert background
    assert all("progress_ts" in p and "progress_seq" in p for p in seen)
    assert all("stage_ts" in p for p in seen)
    collect = [p for p in seen if p.get("stage") == "collect"]
    assert collect
    assert all("collect_timeout_s" in p for p in collect)
    # Progress timestamp never moves backwards and training steps advance it.
    seqs = [int(p["progress_seq"]) for p in seen]
    assert seqs == sorted(seqs)


def test_background_thread_refreshes_heartbeat(tmp_path, monkeypatch):
    """A long stage must not look stale: the worker thread writes too."""
    from training import pipeline

    monkeypatch.setattr(pipeline, "HEARTBEAT_INTERVAL_SECONDS", 0.001)
    threads: list[str] = []
    real_write = pipeline.write_heartbeat

    def spy(*args, **kwargs):
        threads.append(threading.current_thread().name)
        return real_write(*args, **kwargs)

    monkeypatch.setattr(pipeline, "write_heartbeat", spy)
    profile = replace(
        pipeline.SMOKE_PROFILE,
        iterations=1,
        games_per_iteration=1,
        train_steps=1,
    )
    pipeline.run_training(
        profile,
        run_id="hb-thread",
        base_dir=tmp_path / "runs",
        data_dir=tmp_path / "data",
    )
    assert "trainer-heartbeat" in threads