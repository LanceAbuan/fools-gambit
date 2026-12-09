"""Phase D slice D-3: frozen eval-set path + cached-load orchestration."""
from __future__ import annotations

from pathlib import Path

from training import eval_scoring
from training.eval_scoring import load_cached_eval_set, resolve_eval_set_path
from training.eval_set import EVAL_SET_FILENAME


def test_resolve_defaults_to_run_root(tmp_path):
    assert resolve_eval_set_path(None, tmp_path) == tmp_path / EVAL_SET_FILENAME


def test_resolve_configured_path_wins(tmp_path):
    configured = tmp_path / "custom" / "set.npz"
    assert resolve_eval_set_path(str(configured), tmp_path) == configured
    assert resolve_eval_set_path(configured, tmp_path) == configured


def test_cache_loads_once_per_path(tmp_path, monkeypatch):
    calls = []

    def fake_load(path):
        calls.append(Path(path))
        return {"path": Path(path).name}

    monkeypatch.setattr(eval_scoring, "load_eval_set", fake_load)
    cache: dict = {}
    first_path = tmp_path / "a" / EVAL_SET_FILENAME
    second_path = tmp_path / "b" / EVAL_SET_FILENAME

    data_a = load_cached_eval_set(first_path, cache)
    assert data_a == {"path": EVAL_SET_FILENAME}
    assert load_cached_eval_set(first_path, cache) is data_a
    assert calls == [first_path]

    data_b = load_cached_eval_set(second_path, cache)
    assert calls == [first_path, second_path]
    assert data_b is not data_a
    assert cache["path"] == str(second_path)
    assert cache["data"] is data_b


def test_cache_is_caller_owned(tmp_path, monkeypatch):
    """Two caches over the same path each load once - no module-global leak."""
    monkeypatch.setattr(eval_scoring, "load_eval_set", lambda path: object())
    path = tmp_path / EVAL_SET_FILENAME
    first, second = {}, {}
    data_first = load_cached_eval_set(path, first)
    data_second = load_cached_eval_set(path, second)
    assert data_first is not data_second
    assert first == {"path": str(path), "data": data_first}
    assert second == {"path": str(path), "data": data_second}


def test_real_eval_set_roundtrip(tmp_path):
    """End-to-end with the real npz builder: load returns tensors."""
    import numpy as np

    from training.eval_set import build_eval_set

    examples = [
        {
            "board_tensor": np.zeros((104, 8, 8), dtype=np.float32),
            "policy": np.full(4672, 1.0 / 4672, dtype=np.float32),
            "value": 0.0,
        }
        for _ in range(4)
    ]
    built = build_eval_set(examples, tmp_path / EVAL_SET_FILENAME, count=2, seed=0)
    assert Path(built).is_file()
    cache: dict = {}
    data = load_cached_eval_set(built, cache)
    assert data is not None
    assert load_cached_eval_set(built, cache) is data
