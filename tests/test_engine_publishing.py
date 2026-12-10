"""Champion manifest publication (plan §9 step 1): bundle, channel, monotonicity.

CPU-only and stdlib-only: checkpoints are plain bytes; torch is never imported.
The interop assertions deliberately cross the trainer/server boundary by
resolving published bundles through ``server.model_registry`` — the real
acceptance for §9 step 1 is "trainer-published artifacts are server-servable".
"""
from __future__ import annotations

import json
import logging
from pathlib import Path

import pytest

from server import model_registry
from training.engine import publishing

PAYLOAD_V1 = b"checkpoint-bytes-v1"
PAYLOAD_V2 = b"checkpoint-bytes-v2"

MODEL_CONFIG = {"dim": 32, "depth": 4}


def _publish(root: Path, tmp: Path, *, payload: bytes = PAYLOAD_V1, generation: int | None = 7):
    """Write a fake checkpoint to disk and publish it; returns the model id."""
    ckpt = tmp / "runs" / "scratch" / "checkpoints" / "tiny-0007.pt"
    ckpt.parent.mkdir(parents=True, exist_ok=True)
    ckpt.write_bytes(payload)
    return publishing.publish_champion_manifest(
        root,
        ckpt,
        tag="tiny-0007",
        elo=912.5,
        regime="scratch",
        run_id="run-abc",
        model_config=MODEL_CONFIG,
        glicko={"r": 912.5, "rd": 55.0},
        generation=generation,
    )


def test_publish_writes_immutable_bundle_and_channel(tmp_path: Path):
    root = tmp_path / "artifacts"
    model_id = _publish(root, tmp_path)

    bundle = root / "artifacts" / model_id
    manifest = json.loads((bundle / "manifest.json").read_text(encoding="utf-8"))
    assert manifest["kind"] == "model"
    assert manifest["metadata"]["tag"] == "tiny-0007"
    assert manifest["metadata"]["elo"] == pytest.approx(912.5)
    assert manifest["metadata"]["regime"] == "scratch"
    assert manifest["metadata"]["run_id"] == "run-abc"
    assert manifest["metadata"]["generation"] == 7
    assert manifest["metadata"]["model_config"] == MODEL_CONFIG
    assert manifest["metadata"]["checkpoint_file"] == "model.pt"
    assert manifest["files"]["model.pt"]["size"] == len(PAYLOAD_V1)
    assert (bundle / "model.pt").read_bytes() == PAYLOAD_V1

    channel = json.loads((root / "channels" / "champion").read_text(encoding="utf-8"))
    assert channel["schema_version"] == 1
    assert channel["model_id"] == model_id
    assert channel["generation"] == 7
    assert channel["tag"] == "tiny-0007"
    assert channel["manifest_sha256"] == model_id
    assert channel["promoted_at"] > 0


def test_published_artifact_is_server_servable(tmp_path: Path):
    """The §9 step 1 acceptance: what the trainer publishes, the server serves."""
    root = tmp_path / "artifacts"
    model_id = _publish(root, tmp_path)

    ref = model_registry.resolve_manifest_model(root, channel="champion", verify=True)
    assert ref is not None and ref.is_manifest
    assert ref.model_id == model_id
    assert ref.tag == "tiny-0007"
    assert ref.generation == 7

    pinned = model_registry.resolve_model_by_id(
        model_id, root, tmp_path / "runs", repo_root=tmp_path
    )
    assert pinned is not None and pinned.model_id == model_id


def test_republish_identical_content_deduplicates(tmp_path: Path):
    root = tmp_path / "artifacts"
    first = _publish(root, tmp_path, generation=7)
    second = _publish(root, tmp_path, generation=7)  # byte-identical manifest content

    assert first == second  # content-addressed identity
    bundles = [p for p in (root / "artifacts").iterdir() if p.is_dir()]
    assert len(bundles) == 1
    channel = json.loads((root / "channels" / "champion").read_text(encoding="utf-8"))
    assert channel["generation"] == 7


def test_new_generation_publishes_new_artifact(tmp_path: Path):
    """The checkpoint bytes plus the generation are the manifest content: a new
    generation is a new immutable artifact, and the channel follows it."""
    root = tmp_path / "artifacts"
    first = _publish(root, tmp_path, generation=7)
    second = _publish(root, tmp_path, generation=8)

    assert first != second
    channel = json.loads((root / "channels" / "champion").read_text(encoding="utf-8"))
    assert channel["generation"] == 8
    assert channel["model_id"] == second


def test_channel_is_monotonic_in_generation(tmp_path: Path):
    root = tmp_path / "artifacts"
    _publish(root, tmp_path, generation=9)
    _publish(root, tmp_path, payload=PAYLOAD_V2, generation=3)  # older generation

    channel = json.loads((root / "channels" / "champion").read_text(encoding="utf-8"))
    assert channel["generation"] == 9  # older publish did not regress the channel
    ref = model_registry.resolve_manifest_model(root)
    assert ref is not None
    assert (ref.bundle_dir / "model.pt").read_bytes() == PAYLOAD_V1


def test_equal_generation_with_new_content_advances(tmp_path: Path):
    root = tmp_path / "artifacts"
    _publish(root, tmp_path, payload=PAYLOAD_V1, generation=7)
    new_id = _publish(root, tmp_path, payload=PAYLOAD_V2, generation=7)

    channel = json.loads((root / "channels" / "champion").read_text(encoding="utf-8"))
    assert channel["model_id"] == new_id


def test_best_effort_never_raises(tmp_path: Path, caplog: pytest.LogCaptureFixture):
    blocker = tmp_path / "not-a-dir"
    blocker.write_bytes(b"")  # unwritable "root": a file, not a directory
    ckpt = tmp_path / "c.pt"
    ckpt.write_bytes(PAYLOAD_V1)

    with caplog.at_level(logging.WARNING, logger="training.engine.publishing"):
        result = publishing.publish_champion_manifest_best_effort(
            blocker,
            ckpt,
            tag="t",
            elo=800.0,
            regime="scratch",
            run_id="r",
            model_config=MODEL_CONFIG,
        )
    assert result is None
    assert "manifest publication failed" in caplog.text


def test_default_root_and_channel_match_server(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    monkeypatch.setenv("FSG_ARTIFACTS", str(tmp_path / "custom"))
    monkeypatch.setenv("FSG_ARTIFACT_CHANNEL", "candidate")
    assert publishing.default_artifacts_root() == tmp_path / "custom"
    assert publishing.default_channel() == "candidate"

    monkeypatch.delenv("FSG_ARTIFACTS")
    monkeypatch.delenv("FSG_ARTIFACT_CHANNEL")
    assert publishing.default_artifacts_root().name == "artifacts"
    assert publishing.default_channel() == "champion"


def test_new_run_lineage_takes_over_channel_with_lower_generation(tmp_path: Path):
    root = tmp_path / "artifacts"
    _publish(root, tmp_path, generation=9)  # run-abc reaches generation 9

    ckpt = tmp_path / "runs" / "scratch" / "checkpoints" / "other.pt"
    ckpt.parent.mkdir(parents=True, exist_ok=True)
    ckpt.write_bytes(PAYLOAD_V2)
    new_id = publishing.publish_champion_manifest(
        root,
        ckpt,
        tag="other-0001",
        elo=900.0,
        regime="scratch",
        run_id="run-xyz",
        model_config=MODEL_CONFIG,
        generation=1,
    )

    channel = json.loads((root / "channels" / "champion").read_text(encoding="utf-8"))
    assert channel["model_id"] == new_id
    assert channel["generation"] == 1
    assert channel["run_id"] == "run-xyz"


def test_older_same_run_publish_is_refused(tmp_path: Path):
    root = tmp_path / "artifacts"
    _publish(root, tmp_path, generation=9)
    assert _publish(root, tmp_path, payload=PAYLOAD_V2, generation=3) is None
    channel = json.loads((root / "channels" / "champion").read_text(encoding="utf-8"))
    assert channel["generation"] == 9


def test_store_resolve_reads_trainer_json_channel(tmp_path: Path):
    from training.engine.artifacts import ArtifactStore

    root = tmp_path / "artifacts"
    model_id = _publish(root, tmp_path, generation=3)

    store = ArtifactStore(root)
    assert store.resolve("champion").artifact_id == model_id


def test_store_bare_channel_round_trip(tmp_path: Path):
    from training.engine.artifacts import ArtifactStore

    root = tmp_path / "artifacts"
    store = ArtifactStore(root)
    manifest = store.write({"model.pt": b"x"}, kind="model", metadata={"run_id": "r"})
    store.publish("latest", manifest)

    assert store.resolve("latest").artifact_id == manifest.artifact_id


def test_atomic_write_json_is_thread_safe(tmp_path: Path, monkeypatch):
    import threading

    from training.engine import publishing

    # Force the same pid so only the thread id can keep temp files apart.
    monkeypatch.setattr(publishing.os, "getpid", lambda: 12345)
    path = tmp_path / "channel"
    errors = []

    def writer(tag):
        try:
            for _ in range(25):
                publishing._atomic_write_json(path, {"writer": tag})
        except Exception as exc:  # noqa: BLE001 - collected for assertion
            errors.append(exc)

    threads = [threading.Thread(target=writer, args=(n,)) for n in range(4)]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join()

    assert errors == []
    assert json.loads(path.read_text(encoding="utf-8"))["writer"] in range(4)
