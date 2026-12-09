"""Manifest-first model registry (ENG-8): resolution, fallback, pinning, verification.

CPU-only: bundles carry fake weight payloads (plain bytes); torch is never
imported. The registry contract under test:

* manifest-first resolution from published channels, legacy
  ``runs/*/champion.json`` pointers as fallback;
* two accepted on-disk layouts (artifact store and serving-plan);
* pin-by-id resolution independent of the current channel;
* ``verify=True`` content checks with safe fallback;
* channel ids can never traverse out of the artifact root.
"""
from __future__ import annotations

import hashlib
import json
import os
import shutil
from pathlib import Path

import pytest

from server import model_registry
from training.engine.artifacts import ArtifactManifest, ArtifactStore

MODEL_CONFIG = {"dim": 16, "depth": 2}  # opaque to the registry; round-trips only


def _meta(**over: object) -> dict[str, object]:
    meta: dict[str, object] = {
        "tag": "gen-0001",
        "elo": 915.0,
        "regime": "scratch",
        "generation": 1,
        "model_config": MODEL_CONFIG,
    }
    meta.update(over)
    return meta


def _bundle(
    root: Path,
    *,
    metadata: dict[str, object] | None = None,
    name: str = "model.pt",
    payload: bytes = b"weights-v1",
    kind: str = "model",
) -> ArtifactManifest:
    store = ArtifactStore(root)
    return store.write({name: payload}, kind=kind, metadata=dict(metadata or _meta()))


def _publish(root: Path, manifest: ArtifactManifest, channel: str = "champion") -> Path:
    return ArtifactStore(root).publish(channel, manifest)


def _legacy_pointer(
    runs: Path,
    regime: str,
    tag: str,
    *,
    payload: bytes = b"legacy-weights",
    elo: float | None = 700.0,
) -> Path:
    ckpt = runs / regime / "checkpoints" / f"{tag}.pt"
    ckpt.parent.mkdir(parents=True, exist_ok=True)
    ckpt.write_bytes(payload)
    pointer = runs / regime / "champion.json"
    pointer.write_text(
        json.dumps({"tag": tag, "checkpoint_path": str(ckpt), "elo": elo}),
        encoding="utf-8",
    )
    return pointer


# -- manifest resolution -----------------------------------------------------


def test_artifact_store_layout_resolves(tmp_path: Path):
    root = tmp_path / "store"
    manifest = _bundle(root)
    _publish(root, manifest, "champion")

    ref = model_registry.resolve_manifest_model(root, channel="champion")
    assert ref is not None and ref.is_manifest
    assert ref.model_id == manifest.artifact_id
    assert ref.tag == "gen-0001"
    assert ref.elo == pytest.approx(915.0)
    assert ref.regime == "scratch"
    assert ref.generation == 1
    assert ref.model_config == MODEL_CONFIG
    assert ref.checkpoint_path.name == "model.pt"
    assert ref.checkpoint_path.is_file()
    assert ref.bundle_dir is not None
    assert ref.manifest is not None
    assert ref.mtime > 0


def test_channel_json_object_forms(tmp_path: Path):
    root = tmp_path / "root"
    manifest = _bundle(root)
    channels = root / "channels"
    channels.mkdir(parents=True)

    (channels / "champion.json").write_text(
        json.dumps({"model_id": manifest.artifact_id}), encoding="utf-8"
    )
    ref = model_registry.resolve_manifest_model(root)
    assert ref is not None and ref.model_id == manifest.artifact_id

    (channels / "champion.json").write_text(
        json.dumps({"artifact_id": manifest.artifact_id}), encoding="utf-8"
    )
    ref = model_registry.resolve_manifest_model(root)
    assert ref is not None and ref.model_id == manifest.artifact_id

    (channels / "champion.json").write_text(
        json.dumps({"id": manifest.artifact_id}), encoding="utf-8"
    )
    ref = model_registry.resolve_manifest_model(root)
    assert ref is not None and ref.model_id == manifest.artifact_id


def test_serving_plan_layout_models_dir(tmp_path: Path):
    """The plan layout: ``<root>/models/<id>/manifest.json`` + ``champion.json``."""
    root = tmp_path / "root"
    manifest = _bundle(root, metadata=_meta(tag="plan-model"))
    plan_dir = root / "models" / manifest.artifact_id
    shutil.copytree(root / "artifacts" / manifest.artifact_id, plan_dir)
    channels = root / "channels"
    channels.mkdir(parents=True)
    (channels / "champion.json").write_text(
        json.dumps({"model_id": manifest.artifact_id}), encoding="utf-8"
    )

    ref = model_registry.resolve_manifest_model(root)
    assert ref is not None and ref.is_manifest
    assert ref.tag == "plan-model"
    assert ref.checkpoint_path.parent == plan_dir


def test_missing_empty_or_foreign_channels_resolve_to_none(tmp_path: Path):
    root = tmp_path / "root"
    assert model_registry.resolve_manifest_model(root) is None  # nothing published

    channels = root / "channels"
    channels.mkdir(parents=True)
    for content in ("", "   \n", "no-such-model"):
        (channels / "champion").write_text(content, encoding="utf-8")
        assert model_registry.resolve_manifest_model(root) is None

    # A published non-model artifact is never served as a chess model.
    other = _bundle(root, metadata=_meta(tag="dataset"), kind="dataset")
    _publish(root, other)
    assert model_registry.resolve_manifest_model(root) is None


def test_checkpoint_selection_rules(tmp_path: Path):
    # Single .pt file with no explicit metadata: found by convention.
    root = tmp_path / "convention"
    manifest = _bundle(root, metadata=_meta(tag="convention"), name="weights.pt")
    _publish(root, manifest)
    ref = model_registry.resolve_manifest_model(root)
    assert ref is not None and ref.checkpoint_path.name == "weights.pt"

    # Two .pt files without an explicit pointer: ambiguous → unusable.
    ambiguous = tmp_path / "ambiguous"
    m2 = ArtifactStore(ambiguous).write(
        {"a.pt": b"one", "b.pt": b"two"}, kind="model", metadata=_meta(tag="ambiguous")
    )
    _publish(ambiguous, m2)
    assert model_registry.resolve_manifest_model(ambiguous) is None

    # Explicit checkpoint_file metadata disambiguates.
    explicit = tmp_path / "explicit"
    m3 = _bundle(
        explicit, metadata={**_meta(tag="explicit"), "checkpoint_file": "a.pt"}, name="a.pt"
    )
    (explicit / "artifacts" / m3.artifact_id / "b.pt").write_bytes(b"other")
    _publish(explicit, m3)
    ref = model_registry.resolve_manifest_model(explicit)
    assert ref is not None and ref.checkpoint_path.name == "a.pt"


# -- precedence and legacy fallback ------------------------------------------


def test_manifest_first_wins_then_falls_back_to_legacy(tmp_path: Path):
    root = tmp_path / "root"
    runs = tmp_path / "runs"
    manifest = _bundle(root, metadata=_meta(tag="gen-0002"))
    _publish(root, manifest)
    _legacy_pointer(runs, "scratch", "old", elo=700.0)

    ref = model_registry.resolve_model(root, runs, repo_root=tmp_path)
    assert ref is not None and ref.is_manifest and ref.tag == "gen-0002"

    (root / "channels" / "champion").unlink()
    ref = model_registry.resolve_model(root, runs, repo_root=tmp_path)
    assert ref is not None and ref.source == "legacy" and ref.tag == "old"
    assert ref.model_id.startswith("legacy:")


def test_legacy_ref_relative_path_null_elo_and_stable_id(tmp_path: Path):
    runs = tmp_path / "runs"
    ckpt = runs / "scratch" / "checkpoints" / "tiny.pt"
    ckpt.parent.mkdir(parents=True)
    ckpt.write_bytes(b"tiny-weights")
    pointer = runs / "scratch" / "champion.json"
    pointer.write_text(
        json.dumps(
            {
                "tag": "tiny",
                "checkpoint_path": "runs/scratch/checkpoints/tiny.pt",  # relative
                "elo": None,
            }
        ),
        encoding="utf-8",
    )

    ref = model_registry.resolve_legacy_model(runs, repo_root=tmp_path)
    assert ref is not None
    assert ref.checkpoint_path == ckpt  # resolved against repo_root
    assert ref.elo == pytest.approx(800.0)  # null elo → base

    again = model_registry.resolve_legacy_model(runs, repo_root=tmp_path)
    assert again is not None and again.model_id == ref.model_id  # stable identity

    ckpt.write_bytes(b"tiny-weights-v2")  # new content → new identity
    evolved = model_registry.resolve_legacy_model(runs, repo_root=tmp_path)
    assert evolved is not None and evolved.model_id != ref.model_id


def test_legacy_newest_pointer_wins(tmp_path: Path):
    runs = tmp_path / "runs"
    old = _legacy_pointer(runs, "scratch", "old")
    new = _legacy_pointer(runs, "finetune", "new", payload=b"newer-weights")
    future = old.stat().st_mtime + 100
    os.utime(new, (future, future))

    refs = model_registry.resolve_legacy_models(runs, repo_root=tmp_path)
    assert [r.tag for r in refs] == ["new", "old"]
    top = model_registry.resolve_legacy_model(runs, repo_root=tmp_path)
    assert top is not None and top.tag == "new"


# -- pin-by-id ---------------------------------------------------------------


def test_resolve_by_id_ignores_current_channel(tmp_path: Path):
    root = tmp_path / "root"
    published = _bundle(root, metadata=_meta(tag="published"))
    _publish(root, published)
    unpublished = _bundle(root, metadata=_meta(tag="unpublished"))
    runs = tmp_path / "runs"

    current = model_registry.resolve_model(root, runs, repo_root=tmp_path)
    assert current is not None and current.model_id == published.artifact_id

    pinned = model_registry.resolve_model_by_id(
        unpublished.artifact_id, root, runs, repo_root=tmp_path
    )
    assert pinned is not None and pinned.tag == "unpublished"

    assert (
        model_registry.resolve_model_by_id("0" * 64, root, runs, repo_root=tmp_path) is None
    )
    assert model_registry.resolve_model_by_id("", root, runs, repo_root=tmp_path) is None


def test_resolve_by_id_legacy_survives_newer_publish(tmp_path: Path):
    """A pinned legacy id stays resolvable after a newer pointer is published."""
    runs = tmp_path / "runs"
    old = _legacy_pointer(runs, "scratch", "old")
    new = _legacy_pointer(runs, "finetune", "new", payload=b"newer-weights")
    future = old.stat().st_mtime + 100
    os.utime(new, (future, future))

    refs = model_registry.resolve_legacy_models(runs, repo_root=tmp_path)
    assert [r.tag for r in refs] == ["new", "old"]
    old_ref = refs[1]

    pinned = model_registry.resolve_model_by_id(
        old_ref.model_id, tmp_path / "no-artifacts", runs, repo_root=tmp_path
    )
    assert pinned is not None and pinned.tag == "old"


# -- verification ------------------------------------------------------------


def test_verify_true_rejects_tampered_bundle_and_falls_back(tmp_path: Path):
    root = tmp_path / "root"
    runs = tmp_path / "runs"
    manifest = _bundle(root, metadata=_meta(tag="tampered"))
    _publish(root, manifest)
    _legacy_pointer(runs, "scratch", "old")

    ok = model_registry.resolve_model(root, runs, repo_root=tmp_path, verify=True)
    assert ok is not None and ok.is_manifest

    # Tamper: same size, different bytes → sha256 mismatch.
    (root / "artifacts" / manifest.artifact_id / "model.pt").write_bytes(b"weights-vX")
    ref = model_registry.resolve_model(root, runs, repo_root=tmp_path, verify=True)
    assert ref is not None and ref.source == "legacy"  # safe fallback

    pinned = model_registry.resolve_model_by_id(
        manifest.artifact_id, root, runs, repo_root=tmp_path, verify=True
    )
    assert pinned is None

    # The hot path (verify=False) stays structural-only and still resolves.
    fast = model_registry.resolve_model(root, runs, repo_root=tmp_path)
    assert fast is not None and fast.is_manifest


def test_verify_bundle_rejects_content_id_mismatch(tmp_path: Path):
    manifest = ArtifactManifest(
        kind="model",
        files={"model.pt": {"sha256": hashlib.sha256(b"w").hexdigest(), "size": 1}},
        artifact_id="0" * 64,  # valid hex, but not this manifest's content hash
    )
    with pytest.raises(ValueError, match="artifact_id"):
        model_registry.verify_bundle(manifest, tmp_path)


def test_verify_bundle_detects_missing_size_and_hash(tmp_path: Path):
    bundle = tmp_path / "bundle"
    bundle.mkdir()
    payload = b"weights"
    manifest = ArtifactManifest(
        kind="model",
        files={
            "model.pt": {
                "sha256": hashlib.sha256(payload).hexdigest(),
                "size": len(payload),
            }
        },
    )
    with pytest.raises(FileNotFoundError):
        model_registry.verify_bundle(manifest, bundle)  # file missing

    (bundle / "model.pt").write_bytes(payload[:3])  # size mismatch
    with pytest.raises(ValueError, match="size"):
        model_registry.verify_bundle(manifest, bundle)

    (bundle / "model.pt").write_bytes(b"Xeights")  # same size, wrong hash
    with pytest.raises(ValueError, match="sha256"):
        model_registry.verify_bundle(manifest, bundle)

    (bundle / "model.pt").write_bytes(payload)
    model_registry.verify_bundle(manifest, bundle)  # intact bundle passes


# -- traversal safety --------------------------------------------------------


def test_channel_id_cannot_traverse_out_of_root(tmp_path: Path):
    root = tmp_path / "root"
    manifest = _bundle(root, metadata=_meta(tag="evil"))
    # A readable manifest planted at the traversal-normalized location: the id
    # mismatch (sha256 hex vs "../evil") must keep it unresolvable.
    shutil.copytree(root / "artifacts" / manifest.artifact_id, root / "evil")
    channels = root / "channels"
    channels.mkdir(parents=True)
    (channels / "champion").write_text("../evil", encoding="utf-8")

    assert model_registry.resolve_manifest_model(root) is None
    assert (
        model_registry.resolve_model_by_id(
            "../evil", root, tmp_path / "runs", repo_root=tmp_path
        )
        is None
    )
