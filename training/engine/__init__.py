"""Clean training-engine contracts and CPU-safe building blocks.

This package is the strangler-fig foundation for the training-engine redesign.
It intentionally has no dependency on the live pipeline, torch, or GPU
runtimes. Existing training code remains the default until each new component
has a parity/contract proof and an explicit opt-in integration.

Imports are lazy so each contract module can be developed and tested in
isolation while the package surface remains convenient for callers.
"""

from __future__ import annotations

from importlib import import_module
from typing import Any

_EXPORTS = {
    "ArtifactManifest": (".artifacts", "ArtifactManifest"),
    "ArtifactStore": (".artifacts", "ArtifactStore"),
    "DeterministicStreams": (".rng", "DeterministicStreams"),
    "EventLog": (".events", "EventLog"),
    "EventRecord": (".events", "EventRecord"),
    "RunSpec": (".spec", "RunSpec"),
    "read_events": (".events", "read_events"),
}

__all__ = [
    "ArtifactManifest",
    "ArtifactStore",
    "DeterministicStreams",
    "EventLog",
    "EventRecord",
    "RunSpec",
    "read_events",
]


def __getattr__(name: str) -> Any:
    try:
        module_name, attribute = _EXPORTS[name]
    except KeyError as exc:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}") from exc
    value = getattr(import_module(module_name, __name__), attribute)
    globals()[name] = value
    return value


def __dir__() -> list[str]:
    return sorted(set(globals()) | set(__all__))