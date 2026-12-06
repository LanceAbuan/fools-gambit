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
    "GateEvidence": (".measurement", "GateEvidence"),
    "GateGame": (".measurement", "GateGame"),
    "MeasurementError": (".measurement", "MeasurementError"),
    "PromotionPolicy": (".measurement", "PromotionPolicy"),
    "PromotionVerdict": (".measurement", "PromotionVerdict"),
    "Rating": (".measurement", "Rating"),
    "RunSpec": (".spec", "RunSpec"),
    "decide": (".measurement", "decide"),
    "expected_score": (".measurement", "expected_score"),
    "rate_inactive": (".measurement", "rate_inactive"),
    "rate_match": (".measurement", "rate_match"),
    "rate_player": (".measurement", "rate_player"),
    "read_events": (".events", "read_events"),
    "score_rate": (".measurement", "score_rate"),
    "sprt_bounds": (".measurement", "sprt_bounds"),
    "sprt_state": (".measurement", "sprt_state"),
    "trinomial_llr": (".measurement", "trinomial_llr"),
    "wilson_lower_bound": (".measurement", "wilson_lower_bound"),
}

__all__ = [
    "ArtifactManifest",
    "ArtifactStore",
    "DeterministicStreams",
    "EventLog",
    "EventRecord",
    "GateEvidence",
    "GateGame",
    "MeasurementError",
    "PromotionPolicy",
    "PromotionVerdict",
    "Rating",
    "RunSpec",
    "decide",
    "expected_score",
    "rate_inactive",
    "rate_match",
    "rate_player",
    "read_events",
    "score_rate",
    "sprt_bounds",
    "sprt_state",
    "trinomial_llr",
    "wilson_lower_bound",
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