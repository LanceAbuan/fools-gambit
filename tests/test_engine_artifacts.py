"""CPU-only contract tests for training.engine.artifacts."""

import importlib.util
import json
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

try:
    from training.engine.artifacts import ArtifactError, ArtifactManifest, ArtifactStore
except ModuleNotFoundError:  # sibling engine modules may not exist yet
    _path = Path(__file__).resolve().parents[1] / "training" / "engine" / "artifacts.py"
    _spec = importlib.util.spec_from_file_location("engine_artifacts", _path)
    _module = importlib.util.module_from_spec(_spec)
    sys.modules[_spec.name] = _module
    _spec.loader.exec_module(_module)
    ArtifactError = _module.ArtifactError
    ArtifactManifest = _module.ArtifactManifest
    ArtifactStore = _module.ArtifactStore


def test_manifest_round_trip_and_deterministic_ids(tmp_path):
    store = ArtifactStore(tmp_path / "store")
    payloads = {"weights.bin": b"weights", "config.json": b'{"a": 1}'}
    first = store.write(payloads, kind="model", metadata={"b": 2, "a": 1}, clock=lambda: 1.0)
    second = store.write(
        dict(reversed(list(payloads.items()))),
        kind="model",
        metadata={"a": 1, "b": 2},
        clock=lambda: 2.0,
    )
    assert first.artifact_id == second.artifact_id
    assert first.created_at == 1.0
    assert second.created_at == 1.0  # idempotent rewrite returns the stored manifest
    assert first.to_dict() == second.to_dict()
    assert ArtifactManifest.from_dict(first.to_dict()) == first
    assert store.read_manifest(first.artifact_id) == first
    assert store.verify(first) is True
    assert store.artifact_dir(first.artifact_id).name == first.artifact_id
    assert (store.artifact_dir(first.artifact_id) / "weights.bin").read_bytes() == b"weights"


def test_artifact_id_changes_with_content_kind_and_parent(tmp_path):
    store = ArtifactStore(tmp_path)
    base = store.write({"w": b"1"}, kind="model")
    assert store.write({"w": b"2"}, kind="model").artifact_id != base.artifact_id
    assert store.write({"w": b"1"}, kind="other").artifact_id != base.artifact_id
    child = store.write({"w": b"1"}, kind="model", parent_id=base.artifact_id)
    assert child.parent_id == base.artifact_id
    assert child.artifact_id != base.artifact_id


def test_channel_publish_resolve_and_atomic_overwrite(tmp_path):
    store = ArtifactStore(tmp_path)
    first = store.write({"w": b"one"}, kind="model")
    second = store.write({"w": b"two"}, kind="model")
    store.publish("latest", first)
    store.publish("champion", first)
    assert store.resolve("latest") == first
    store.publish("latest", second)
    assert store.resolve("latest") == second
    assert store.resolve("champion") == first
    assert store.channel_path("latest").read_text(encoding="utf-8").strip() == second.artifact_id
    assert sorted(path.name for path in store.channels_dir.iterdir()) == ["champion", "latest"]


def test_verify_detects_size_and_hash_tampering(tmp_path):
    store = ArtifactStore(tmp_path)
    manifest = store.write({"model.bin": b"payload"}, kind="model")
    path = store.artifact_dir(manifest.artifact_id) / "model.bin"
    path.write_bytes(b"payloae")  # same size, different content
    with pytest.raises(ArtifactError, match="sha256 mismatch"):
        store.verify(manifest)
    path.write_bytes(b"short")
    with pytest.raises(ArtifactError, match="size mismatch"):
        store.verify(manifest)
    with pytest.raises(ArtifactError, match="mismatch"):
        store.publish("latest", manifest)


def test_missing_files_and_artifacts_raise_file_not_found(tmp_path):
    store = ArtifactStore(tmp_path)
    manifest = store.write({"model.bin": b"payload"}, kind="model")
    (store.artifact_dir(manifest.artifact_id) / "model.bin").unlink()
    with pytest.raises(FileNotFoundError):
        store.verify(manifest)
    with pytest.raises(FileNotFoundError):
        store.publish("latest", manifest)
    with pytest.raises(FileNotFoundError):
        store.read_manifest("0" * 64)
    with pytest.raises(FileNotFoundError):
        store.resolve("latest")


def test_path_traversal_and_bad_channels_are_rejected(tmp_path):
    store = ArtifactStore(tmp_path)
    bad_names = ["../escape.bin", "..\\escape.bin", "/absolute.bin", "C:/drive.bin"]
    for name in bad_names:
        entry = {"sha256": "0" * 64, "size": 1}
        with pytest.raises(ArtifactError):
            ArtifactManifest(kind="model", files={name: entry})
        with pytest.raises(ArtifactError):
            store.write({name: b"x"}, kind="model")
    for reserved in ("manifest.json", "./manifest.json", "MANIFEST.JSON"):
        with pytest.raises(ArtifactError):
            store.write({reserved: b"{}"}, kind="model")
    manifest = store.write({"ok.bin": b"x"}, kind="model")
    for channel in ("../latest", "..\\latest", "/latest", "bad/channel", ""):
        with pytest.raises(ArtifactError):
            store.publish(channel, manifest)
    with pytest.raises(ArtifactError):
        store.read_manifest("../" + "0" * 64)
    assert not (tmp_path / "escape.bin").exists()


def test_manifest_tampering_is_detected_on_read(tmp_path):
    store = ArtifactStore(tmp_path)
    manifest = store.write({"w": b"x"}, kind="model")
    path = store.artifact_dir(manifest.artifact_id) / "manifest.json"
    data = json.loads(path.read_text(encoding="utf-8"))
    data["metadata"]["tampered"] = True
    path.write_text(json.dumps(data), encoding="utf-8")
    with pytest.raises(ArtifactError, match="artifact_id"):
        store.read_manifest(manifest.artifact_id)
    with pytest.raises(ArtifactError, match="artifact_id"):
        store.verify(manifest)

def test_non_canonical_paths_are_rejected(tmp_path):
    store = ArtifactStore(tmp_path / "artifacts")
    for name in ("./w", "a//b", "a/./b"):
        with pytest.raises(ArtifactError, match="non-canonical"):
            store.write({name: b"x"}, kind="model")

    manifest = store.write({"a/b": b"x", "w": b"y"}, kind="model")
    assert set(manifest.files) == {"a/b", "w"}


def test_manifest_is_deeply_immutable(tmp_path):
    store = ArtifactStore(tmp_path / "artifacts")
    manifest = store.write(
        {"model.pt": b"x"},
        kind="model",
        metadata={"nested": {"values": [1, 2]}},
    )

    with pytest.raises(TypeError):
        manifest.files["model.pt"]["size"] = 999
    with pytest.raises(TypeError):
        manifest.metadata["nested"]["values"] = [3]

    # to_dict still returns plain JSON-native copies.
    assert manifest.to_dict()["metadata"]["nested"]["values"] == [1, 2]
    assert store.verify(manifest) is True


def test_parent_id_must_be_an_artifact_id():
    manifest = ArtifactManifest(kind="model", parent_id="a" * 64)
    assert manifest.parent_id == "a" * 64
    with pytest.raises(ArtifactError, match="parent_id"):
        ArtifactManifest(kind="model", parent_id="not-an-artifact-id")


def test_write_fsyncs_each_payload_before_publishing(tmp_path, monkeypatch):
    import training.engine.artifacts as artifacts_module

    fsynced: list[str] = []
    real_fsync_file = artifacts_module.fsync_file

    def recording_fsync(path):
        fsynced.append(Path(path).name)
        real_fsync_file(path)

    monkeypatch.setattr(artifacts_module, "fsync_file", recording_fsync)
    store = ArtifactStore(tmp_path / "store")

    manifest = store.write({"b.bin": b"b", "a.bin": b"a"}, kind="model")

    assert fsynced == ["a.bin", "b.bin"]
    assert store.verify(manifest) is True
