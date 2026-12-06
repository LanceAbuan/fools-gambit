"""Package-level contract for the isolated, CPU-only engine foundation."""

from __future__ import annotations

import importlib
import subprocess
import sys


def test_public_exports_resolve_lazily():
    engine = importlib.import_module("training.engine")
    expected = {
        "ArtifactManifest",
        "ArtifactStore",
        "DeterministicStreams",
        "EventLog",
        "EventRecord",
        "RunSpec",
        "read_events",
    }
    assert expected <= set(engine.__all__)
    for name in expected:
        assert getattr(engine, name) is not None


def test_importing_engine_does_not_import_live_training_or_torch():
    code = """
import sys
import training.engine
blocked = {
    'torch',
    'training.pipeline',
    'training.selfplay',
    'training.rust_workers',
    'training.resume',
}
loaded = sorted(blocked.intersection(sys.modules))
assert not loaded, loaded
"""
    subprocess.run([sys.executable, "-c", code], check=True)


def test_unknown_package_attribute_is_an_error():
    engine = importlib.import_module("training.engine")
    assert not hasattr(engine, "not_a_real_export")