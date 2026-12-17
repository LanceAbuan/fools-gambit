"""ModelServer broken-manifest fallback caching regression tests.

A manifest bundle that resolves structurally can still fail to load (bad
torch payload / failed verification). The server must keep serving the legacy
champion without re-hashing and re-loading the broken bundle on every move,
and pinned lookups for that failed manifest id must reuse the same fallback.
"""
from __future__ import annotations

from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace

from server import model_server
from server.model_registry import ModelRef


def _ref(model_id: str, source: str, tag: str) -> ModelRef:
    return ModelRef(
        model_id=model_id,
        source=source,  # type: ignore[arg-type]
        checkpoint_path=Path(f"/tmp/{tag}.pt"),
        tag=tag,
        elo=800.0,
        regime="scratch",
    )


def _champion(ref: ModelRef) -> model_server.Champion:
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


def test_broken_manifest_uses_cached_legacy_fallback(monkeypatch):
    manifest = _ref("a" * 64, "manifest", "broken-manifest")
    legacy = _ref("legacy:scratch:old:abc", "legacy", "legacy-champion")
    loads: list[str] = []

    def fake_load(ref: ModelRef) -> model_server.Champion:
        loads.append(ref.model_id)
        if ref.source == "manifest":
            raise ValueError("bundle verification failed")
        return _champion(ref)

    monkeypatch.setattr(model_server, "_load_ref", fake_load)
    monkeypatch.setattr(model_server, "registry_resolve_model", lambda *a, **k: manifest)
    monkeypatch.setattr(model_server, "resolve_legacy_models", lambda *a, **k: [legacy])

    server = model_server.ModelServer()
    first = server.current()
    assert first is not None
    assert first.tag == "legacy-champion"
    assert loads == [manifest.model_id, legacy.model_id]

    # Repeated current() calls and pinned lookups reuse the cached fallback:
    # the broken manifest is not retried and the legacy model is not reloaded.
    assert server.current() is first
    assert server.current() is first
    assert server.for_model(manifest.model_id) is first
    assert loads == [manifest.model_id, legacy.model_id]


def test_broken_manifest_fallback_switches_when_new_manifest_publishes(monkeypatch):
    broken = _ref("a" * 64, "manifest", "broken-manifest")
    fixed = _ref("b" * 64, "manifest", "new-manifest")
    legacy = _ref("legacy:scratch:old:abc", "legacy", "legacy-champion")
    current = {"ref": broken}
    loads: list[str] = []

    def fake_load(ref: ModelRef) -> model_server.Champion:
        loads.append(ref.model_id)
        if ref.model_id == broken.model_id:
            raise ValueError("bundle verification failed")
        return _champion(ref)

    monkeypatch.setattr(model_server, "_load_ref", fake_load)
    monkeypatch.setattr(
        model_server, "registry_resolve_model", lambda *a, **k: current["ref"]
    )
    monkeypatch.setattr(model_server, "resolve_legacy_models", lambda *a, **k: [legacy])

    server = model_server.ModelServer()
    fallback = server.current()
    assert fallback is not None and fallback.tag == "legacy-champion"

    current["ref"] = fixed
    published = server.current()
    assert published is not None
    assert published.tag == "new-manifest"
    assert loads.count(broken.model_id) == 1
    assert loads.count(fixed.model_id) == 1
    # Switching back to the same broken manifest still reuses its fallback.
    current["ref"] = broken
    assert server.current() is fallback
    assert loads.count(broken.model_id) == 1


def test_broken_manifest_without_legacy_is_negatively_cached(monkeypatch):
    broken = _ref("a" * 64, "manifest", "broken-manifest")
    legacy = _ref("legacy:scratch:new:333", "legacy", "legacy-new")
    legacy_refs: dict[str, list[ModelRef]] = {"current": []}
    loads: list[str] = []

    def fake_load(ref: ModelRef) -> model_server.Champion:
        loads.append(ref.model_id)
        if ref.source == "manifest":
            raise ValueError("bundle verification failed")
        return _champion(ref)

    monkeypatch.setattr(model_server, "_load_ref", fake_load)
    monkeypatch.setattr(model_server, "registry_resolve_model", lambda *a, **k: broken)
    monkeypatch.setattr(
        model_server, "resolve_legacy_models", lambda *a, **k: legacy_refs["current"]
    )

    server = model_server.ModelServer()
    assert server.current() is None
    assert server.current() is None
    assert server.for_model(broken.model_id) is None
    assert loads.count(broken.model_id) == 1

    # A legacy champion appearing later invalidates the negative cache.
    legacy_refs["current"] = [legacy]
    served = server.current()
    assert served is not None and served.tag == "legacy-new"
    assert loads.count(broken.model_id) == 2
    assert loads.count(legacy.model_id) == 1


def test_transient_manifest_failure_is_not_negatively_cached(monkeypatch):
    manifest = _ref("c" * 64, "manifest", "transient-manifest")
    attempts = {"n": 0}

    def fake_load(ref: ModelRef) -> model_server.Champion:
        attempts["n"] += 1
        if attempts["n"] == 1:
            raise OSError("temporary read failure")
        return _champion(ref)

    monkeypatch.setattr(model_server, "_load_ref", fake_load)
    monkeypatch.setattr(model_server, "registry_resolve_model", lambda *a, **k: manifest)
    monkeypatch.setattr(model_server, "resolve_legacy_models", lambda *a, **k: [])

    server = model_server.ModelServer()
    assert server.current() is None
    served = server.current()
    assert served is not None and served.tag == "transient-manifest"
    assert attempts["n"] == 2


def test_runtime_error_manifest_is_negatively_cached(monkeypatch):
    manifest = _ref("e" * 64, "manifest", "corrupt-manifest")
    loads: list[str] = []

    def fake_load(ref: ModelRef) -> model_server.Champion:
        loads.append(ref.model_id)
        raise RuntimeError("PytorchStreamReader failed reading zip archive")

    monkeypatch.setattr(model_server, "_load_ref", fake_load)
    monkeypatch.setattr(model_server, "registry_resolve_model", lambda *a, **k: manifest)
    monkeypatch.setattr(model_server, "resolve_legacy_models", lambda *a, **k: [])

    server = model_server.ModelServer()
    assert server.current() is None
    assert server.current() is None
    assert server.for_model(manifest.model_id) is None
    assert loads == [manifest.model_id]


def test_failed_manifest_cache_invalidates_on_artifact_change(monkeypatch, tmp_path):
    bundle = tmp_path / "bundle"
    bundle.mkdir()
    checkpoint = bundle / "model.pt"
    checkpoint.write_bytes(b"corrupt")
    manifest = replace(
        _ref("f" * 64, "manifest", "repaired-manifest"),
        checkpoint_path=checkpoint,
        bundle_dir=bundle,
        mtime=10.0,
    )
    attempts = {"n": 0}

    def fake_load(ref: ModelRef) -> model_server.Champion:
        attempts["n"] += 1
        if attempts["n"] == 1:
            raise ValueError("sha256 mismatch")
        return _champion(ref)

    monkeypatch.setattr(model_server, "_load_ref", fake_load)
    monkeypatch.setattr(model_server, "registry_resolve_model", lambda *a, **k: manifest)
    monkeypatch.setattr(model_server, "resolve_legacy_models", lambda *a, **k: [])

    server = model_server.ModelServer()
    assert server.current() is None
    assert server.current() is None
    assert attempts["n"] == 1

    checkpoint.write_bytes(b"repaired weights with new size")
    served = server.current()
    assert served is not None and served.tag == "repaired-manifest"
    assert attempts["n"] == 2


def test_transient_manifest_failure_with_fallback_retries_manifest(monkeypatch):
    manifest = _ref("1" * 64, "manifest", "manifest-recovered")
    legacy = _ref("legacy:scratch:old:abc", "legacy", "legacy-champion")
    manifest_attempts = {"n": 0}
    loads: list[str] = []

    def fake_load(ref: ModelRef) -> model_server.Champion:
        loads.append(ref.model_id)
        if ref.source == "manifest":
            manifest_attempts["n"] += 1
            if manifest_attempts["n"] == 1:
                raise OSError("temporary busy")
        return _champion(ref)

    monkeypatch.setattr(model_server, "_load_ref", fake_load)
    monkeypatch.setattr(model_server, "registry_resolve_model", lambda *a, **k: manifest)
    monkeypatch.setattr(model_server, "resolve_legacy_models", lambda *a, **k: [legacy])

    server = model_server.ModelServer()
    first = server.current()
    assert first is not None and first.tag == "legacy-champion"
    # The transient manifest failure must not cache the fallback: retry now.
    recovered = server.current()
    assert recovered is not None and recovered.tag == "manifest-recovered"
    assert manifest_attempts["n"] == 2
    assert loads == [manifest.model_id, legacy.model_id, manifest.model_id]


def test_transient_fallback_failure_not_cached_when_manifest_permanent(monkeypatch):
    manifest = _ref("2" * 64, "manifest", "broken-manifest")
    legacy = _ref("legacy:scratch:new:333", "legacy", "legacy-new")
    legacy_attempts = {"n": 0}
    loads: list[str] = []

    def fake_load(ref: ModelRef) -> model_server.Champion:
        loads.append(ref.model_id)
        if ref.source == "manifest":
            raise ValueError("sha256 mismatch")
        legacy_attempts["n"] += 1
        if legacy_attempts["n"] == 1:
            raise OSError("temporary fallback read failure")
        return _champion(ref)

    monkeypatch.setattr(model_server, "_load_ref", fake_load)
    monkeypatch.setattr(model_server, "registry_resolve_model", lambda *a, **k: manifest)
    monkeypatch.setattr(model_server, "resolve_legacy_models", lambda *a, **k: [legacy])

    server = model_server.ModelServer()
    assert server.current() is None
    served = server.current()
    assert served is not None and served.tag == "legacy-new"
    assert loads.count(manifest.model_id) == 2
    assert loads.count(legacy.model_id) == 2


def test_transient_runtime_errors_are_not_permanent():
    assert not model_server.ModelServer._permanent_load_error(
        RuntimeError("CUDA out of memory while loading checkpoint")
    )
    assert not model_server.ModelServer._permanent_load_error(
        RuntimeError("device-side assert triggered")
    )
    assert model_server.ModelServer._permanent_load_error(
        RuntimeError("PytorchStreamReader failed reading zip archive")
    )


def test_broken_manifest_fallback_refreshes_on_newer_legacy(monkeypatch):
    broken = _ref("a" * 64, "manifest", "broken-manifest")
    old_legacy = _ref("legacy:scratch:old:111", "legacy", "legacy-old")
    new_legacy = _ref("legacy:scratch:new:222", "legacy", "legacy-new")
    legacy_refs = {"current": [old_legacy]}
    loads: list[str] = []

    def fake_load(ref: ModelRef) -> model_server.Champion:
        loads.append(ref.model_id)
        if ref.source == "manifest":
            raise ValueError("bundle verification failed")
        return _champion(ref)

    monkeypatch.setattr(model_server, "_load_ref", fake_load)
    monkeypatch.setattr(model_server, "registry_resolve_model", lambda *a, **k: broken)
    monkeypatch.setattr(
        model_server, "resolve_legacy_models", lambda *a, **k: legacy_refs["current"]
    )

    server = model_server.ModelServer()
    first = server.current()
    assert first is not None and first.tag == "legacy-old"
    legacy_refs["current"] = [new_legacy]
    newer = server.current()
    assert newer is not None and newer.tag == "legacy-new"
    assert loads == [broken.model_id, old_legacy.model_id, new_legacy.model_id]
