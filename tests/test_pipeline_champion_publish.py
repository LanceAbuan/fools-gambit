"""`_save_champion` integration: legacy pointer + manifest bundle, failure isolation.

Plan §9 step 1: the trainer keeps writing `champion.json` exactly as before and
additionally publishes an immutable manifest bundle. A manifest failure must
never break champion publication (best-effort contract).

Torch is imported by `training.pipeline` at module scope; a duck-typed stub
model provides the config the writer needs (CPU only, no training).
"""
from __future__ import annotations

import json
from pathlib import Path

import pytest

from server import model_registry
from training.engine import publishing
from training.pipeline import _save_champion


class _StubConfig:
    def __init__(self) -> None:
        self.data = {"dim": 16, "depth": 2}

    def to_dict(self) -> dict:
        return dict(self.data)


class _StubModel:
    """Duck-typed stand-in: `_save_champion` only uses `model.config.to_dict()`."""

    def __init__(self) -> None:
        self.config = _StubConfig()


def test_save_champion_writes_pointer_and_manifest(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    monkeypatch.setenv("FSG_ARTIFACTS", str(tmp_path / "artifacts"))
    runs = tmp_path / "runs" / "scratch"
    ckpt = runs / "testrun" / "checkpoints" / "tiny-0003.pt"
    ckpt.parent.mkdir(parents=True, exist_ok=True)
    ckpt.write_bytes(b"weights-tiny-0003")

    _save_champion(
        runs / "champion.json",
        _StubModel(),
        tag="tiny-0003",
        elo=940.0,
        run_id="testrun",
        checkpoint_path=ckpt,
        generation=3,
    )

    # Legacy pointer: unchanged shape, still authoritative.
    pointer = json.loads((runs / "champion.json").read_text(encoding="utf-8"))
    assert pointer["tag"] == "tiny-0003"
    assert pointer["elo"] == pytest.approx(940.0)
    assert pointer["checkpoint_path"] == str(ckpt)

    # Manifest bundle published alongside, server-resolvable.
    ref = model_registry.resolve_manifest_model(
        tmp_path / "artifacts", channel="champion", verify=True
    )
    assert ref is not None and ref.is_manifest
    assert ref.tag == "tiny-0003"
    assert ref.generation == 3


def test_save_champion_survives_manifest_failure(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    runs = tmp_path / "runs" / "scratch"
    runs.mkdir(parents=True)
    ckpt = tmp_path / "tiny-0004.pt"
    ckpt.write_bytes(b"weights")

    def boom(*_args: object, **_kwargs: object) -> None:
        raise RuntimeError("disk exploded")

    # The lazy import inside `_save_champion` resolves the module at call time;
    # patching the module attribute covers both import styles.
    monkeypatch.setattr(publishing, "publish_champion_manifest_best_effort", boom)

    _save_champion(
        runs / "champion.json",
        _StubModel(),
        tag="tiny-0004",
        elo=800.0,
        run_id="testrun",
        checkpoint_path=ckpt,
        generation=4,
    )

    # The legacy pointer was still written — publishing is strictly additive.
    pointer = json.loads((runs / "champion.json").read_text(encoding="utf-8"))
    assert pointer["tag"] == "tiny-0004"
    assert not (tmp_path / "artifacts").exists()


def test_save_champion_rejects_non_finite_elo(tmp_path: Path):
    runs = tmp_path / "runs" / "scratch"
    runs.mkdir(parents=True)
    ckpt = tmp_path / "tiny-0005.pt"
    ckpt.write_bytes(b"weights")
    with pytest.raises(ValueError, match="non-finite champion elo"):
        _save_champion(
            runs / "champion.json",
            _StubModel(),
            tag="tiny-0005",
            elo=float("nan"),
            run_id="testrun",
            checkpoint_path=ckpt,
            generation=5,
        )
    assert not (runs / "champion.json").exists()
