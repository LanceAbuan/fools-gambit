"""/api/checkpoints backed by the model registry (plan §9 step 3).

The old implementation listed the structurally-empty `data/checkpoints`
directory; the pipeline writes `runs/<regime>/<run>/checkpoints` and, since
§9 step 1, content-addressed manifest bundles. The endpoint now lists every
servable model known to the registry — manifest bundles plus legacy champion
pointers, newest first, channel heads flagged.

CPU-only: bundles carry fake weight bytes; torch is never imported.
"""
from __future__ import annotations

import json
import os
import time
from pathlib import Path
from typing import Any

import pytest
from fastapi.testclient import TestClient

from server import config, db, engine, model_server
from server.main import create_app
from training.engine import publishing


@pytest.fixture()
def client(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Any:
    monkeypatch.setattr(config, "DB_PATH", tmp_path / "ck.db")
    monkeypatch.setattr(config, "RUNS_DIR", tmp_path / "runs")
    monkeypatch.setattr(config, "ARTIFACTS_DIR", tmp_path / "artifacts")
    db.reset_for_tests()
    engine.reset_for_tests()
    model_server.reset_for_tests()
    with TestClient(create_app()) as c:
        yield c
    model_server.reset_for_tests()


def _publish(
    root: Path,
    *,
    tag: str,
    generation: int,
    clock: float,
    channel: str = "champion",
) -> str:
    ckpt = root.parent / "src" / f"{tag}.pt"
    ckpt.parent.mkdir(parents=True, exist_ok=True)
    ckpt.write_bytes(f"weights-{tag}".encode())
    return publishing.publish_champion_manifest(
        root,
        ckpt,
        tag=tag,
        elo=900.0 + generation,
        regime="scratch",
        run_id="run-1",
        model_config={"dim": 16},
        generation=generation,
        channel=channel,
        clock=lambda: clock,  # type: ignore[arg-type]
    )


def _legacy_pointer(runs: Path, regime: str, tag: str, mtime: float) -> None:
    ckpt = runs / regime / "checkpoints" / f"{tag}.pt"
    ckpt.parent.mkdir(parents=True, exist_ok=True)
    ckpt.write_bytes(f"weights-{tag}".encode())
    pointer = runs / regime / "champion.json"
    pointer.write_text(
        json.dumps({"tag": tag, "checkpoint_path": str(ckpt), "elo": 700.0}),
        encoding="utf-8",
    )
    os.utime(pointer, (mtime, mtime))


def test_empty_registry_returns_empty_list(client: TestClient):
    assert client.get("/api/checkpoints").json() == {"checkpoints": []}


def test_manifest_bundles_listed_newest_first_with_channel_head(
    client: TestClient, tmp_path: Path
):
    root = tmp_path / "artifacts"
    _publish(root, tag="gen-0001", generation=1, clock=1000.0)
    _publish(root, tag="gen-0002", generation=2, clock=2000.0)

    body = client.get("/api/checkpoints").json()["checkpoints"]
    assert [entry["tag"] for entry in body] == ["gen-0002", "gen-0001"]
    assert all(entry["source"] == "manifest" for entry in body)
    assert [entry["is_channel_head"] for entry in body] == [True, False]
    assert body[0]["generation"] == 2
    assert body[0]["model_id"]
    assert body[0]["checkpoint"].endswith(".pt")
    assert body[0]["updated_at"] == 2000.0


def test_legacy_pointers_listed_with_head_flag(client: TestClient, tmp_path: Path):
    runs = tmp_path / "runs"
    _legacy_pointer(runs, "scratch", "old", mtime=500.0)
    _legacy_pointer(runs, "finetune", "new", mtime=900.0)

    body = client.get("/api/checkpoints").json()["checkpoints"]
    assert [entry["tag"] for entry in body] == ["new", "old"]  # newest pointer first
    assert all(entry["source"] == "legacy" for entry in body)
    assert body[0]["is_channel_head"] is True
    assert body[1]["is_channel_head"] is False
    assert body[0]["model_id"].startswith("legacy:")


def test_mixed_registry_lists_both_sources(client: TestClient, tmp_path: Path):
    """Manifest ids and legacy ids are disjoint namespaces: both stay listed,
    newest across both sources first, each source's head flagged."""
    root = tmp_path / "artifacts"
    _publish(root, tag="gen-0003", generation=3, clock=3000.0)
    _legacy_pointer(tmp_path / "runs", "scratch", "old", mtime=time.time() + 5)

    body = client.get("/api/checkpoints").json()["checkpoints"]
    assert [entry["tag"] for entry in body] == ["old", "gen-0003"]  # pointer mtime wins
    assert {entry["source"] for entry in body} == {"manifest", "legacy"}
    assert next(e for e in body if e["source"] == "manifest")["is_channel_head"] is True
    assert next(e for e in body if e["source"] == "legacy")["is_channel_head"] is True
