"""ONNX export channel compatibility reader (plan §4 Phase B).

The worker fleet publishes `latest.json` (filename, SHA-256, weight version)
next to its ONNX exports. These tests pin the reader contract: BOM tolerance,
relative-path resolution, corrupt-pointer tolerance, hash verification, and
the `/api/checkpoints` surfacing (only when explicitly configured).

CPU-only; torch is never imported.
"""
from __future__ import annotations

import hashlib
import json
import logging
from pathlib import Path
from typing import Any

import pytest
from fastapi.testclient import TestClient

from server import config, db, engine, model_server
from server.main import create_app
from server.model_registry import resolve_onnx_export
from training.engine.publishing import read_onnx_pointer

WEIGHTS = b"fake-onnx-export-bytes"


def _write_export(models_dir: Path, *, version: int = 7, bom: bool = False) -> Path:
    models_dir.mkdir(parents=True, exist_ok=True)
    onnx = models_dir / f"model-{version}.onnx"
    onnx.write_bytes(WEIGHTS)
    payload = {
        "weight_version": version,
        "path": onnx.name,  # filename-only: the worker pointer contract
        "sha256": hashlib.sha256(WEIGHTS).hexdigest(),
        "exported_at": 1234.5,
    }
    text = json.dumps(payload, indent=2)
    (models_dir / "latest.json").write_bytes(
        (b"\xef\xbb\xbf" + text.encode("utf-8")) if bom else text.encode("utf-8")
    )
    return onnx


# -- engine reader ------------------------------------------------------------


def test_read_onnx_pointer_resolves_relative_filename(tmp_path: Path):
    onnx = _write_export(tmp_path / "onnx")
    pointer = read_onnx_pointer(tmp_path / "onnx")
    assert pointer is not None
    assert pointer.weight_version == 7
    assert pointer.path == onnx
    assert pointer.sha256 == hashlib.sha256(WEIGHTS).hexdigest()
    assert pointer.exported_at == pytest.approx(1234.5)


def test_read_onnx_pointer_tolerates_bom(tmp_path: Path):
    _write_export(tmp_path / "onnx", bom=True)
    assert read_onnx_pointer(tmp_path / "onnx") is not None


def test_read_onnx_pointer_missing_dir_is_none(tmp_path: Path):
    assert read_onnx_pointer(tmp_path / "nope") is None


def test_read_onnx_pointer_corrupt_is_none_with_warning(
    tmp_path: Path, caplog: pytest.LogCaptureFixture
):
    models = tmp_path / "onnx"
    models.mkdir()
    (models / "latest.json").write_bytes(b"{not json")
    with caplog.at_level(logging.WARNING, logger="training.engine.publishing"):
        assert read_onnx_pointer(models) is None
    assert "corrupt onnx pointer" in caplog.text


# -- registry adapter ---------------------------------------------------------


def test_resolve_onnx_export_none_when_unconfigured():
    assert resolve_onnx_export(None) is None


def test_resolve_onnx_export_verify_checks_hash(tmp_path: Path):
    models = tmp_path / "onnx"
    _write_export(models)
    ref = resolve_onnx_export(models, verify=True)
    assert ref is not None
    assert ref.model_id == "onnx:v7"

    models.joinpath("model-7.onnx").write_bytes(b"tampered")
    assert resolve_onnx_export(models, verify=True) is None  # hash mismatch
    assert resolve_onnx_export(models) is not None  # hot path stays structural


def test_resolve_onnx_export_unreadable_file_fails_verify(tmp_path: Path, monkeypatch):
    models = tmp_path / "onnx"
    _write_export(models)
    from server import model_registry

    def boom(_path):
        raise PermissionError("unreadable")

    monkeypatch.setattr(model_registry, "_sha256_file", boom)
    assert resolve_onnx_export(models, verify=True) is None


def test_resolve_onnx_export_missing_file_fails_verify(tmp_path: Path):
    models = tmp_path / "onnx"
    onnx = _write_export(models)
    onnx.unlink()
    assert resolve_onnx_export(models, verify=True) is None
    assert resolve_onnx_export(models) is not None


# -- endpoint integration -----------------------------------------------------


@pytest.fixture()
def client(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Any:
    monkeypatch.setattr(config, "DB_PATH", tmp_path / "ck.db")
    monkeypatch.setattr(config, "RUNS_DIR", tmp_path / "runs")
    monkeypatch.setattr(config, "ARTIFACTS_DIR", tmp_path / "artifacts")
    monkeypatch.setattr(config, "ONNX_MODELS_DIR", None)
    db.reset_for_tests()
    engine.reset_for_tests()
    model_server.reset_for_tests()
    with TestClient(create_app()) as c:
        yield c
    model_server.reset_for_tests()


def test_endpoint_hides_onnx_when_unconfigured(client: TestClient, tmp_path: Path):
    _write_export(tmp_path / "onnx")
    assert client.get("/api/checkpoints").json() == {"checkpoints": []}


def test_endpoint_lists_onnx_when_configured(
    client: TestClient, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    monkeypatch.setattr(config, "ONNX_MODELS_DIR", tmp_path / "onnx")
    _write_export(tmp_path / "onnx")

    body = client.get("/api/checkpoints").json()["checkpoints"]
    assert len(body) == 1
    entry = body[0]
    assert entry["source"] == "onnx"
    assert entry["model_id"] == "onnx:v7"
    assert entry["is_channel_head"] is True
    assert entry["checkpoint"].endswith("model-7.onnx")
    assert entry["updated_at"] == pytest.approx(1234.5)
