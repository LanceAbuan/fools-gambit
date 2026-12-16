"""Frozen eval-set scoring orchestration (plan Phase D, slice D-3).

The frozen eval set (``training/eval_set.py``) is the comparable progress
series: identical positions scored every ``eval_every`` iterations with
proper scoring rules. The pipeline's inline block resolved the eval-set
path, cached the loaded tensors keyed by path, and called ``score``; those
mechanics live here as named, testable units. The cache is passed in by
the caller (the pipeline keeps its process-level cache) so cross-run
behavior is unchanged.
"""
from __future__ import annotations

from pathlib import Path
from typing import Any

from .eval_set import EVAL_SET_FILENAME, load_eval_set, verify_eval_set_file

__all__ = ["load_cached_eval_set", "resolve_eval_set_path"]


def resolve_eval_set_path(configured: str | Path | None, run_root: Path) -> Path:
    """Configured path wins; default is ``<run root>/eval_set.npz``."""

    return Path(configured) if configured else run_root / EVAL_SET_FILENAME


def load_cached_eval_set(path: Path, cache: dict[str, Any]) -> Any:
    """Load the frozen tensors once per path; reuse the cached copy after.

    The cache is a caller-owned dict (``{"path": ..., "data": ...}``), so a
    long-lived process scores repeated iterations without re-reading the
    npz while a path change (new run/lineage) reloads it.
    """

    fingerprint: tuple[int, int] | None = None
    if path.is_file():
        try:
            stat = path.stat()
            fingerprint = (stat.st_mtime_ns, stat.st_size)
        except OSError:
            fingerprint = None
    reload = cache.get("path") != str(path)
    if not reload and fingerprint is not None and cache.get("fingerprint") not in (None, fingerprint):
        reload = True
    if reload:
        if path.is_file():
            verify_eval_set_file(path)
        cache["data"] = load_eval_set(path)
        cache["path"] = str(path)
        if fingerprint is not None:
            cache["fingerprint"] = fingerprint
        else:
            cache.pop("fingerprint", None)
    return cache["data"]