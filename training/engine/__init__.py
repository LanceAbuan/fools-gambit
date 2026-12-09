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
    "Learner": (".learner", "Learner"),
    "LearnerError": (".learner", "LearnerError"),
    "LearnerExample": (".learner", "LearnerExample"),
    "MeasurementError": (".measurement", "MeasurementError"),
    "OrchestratorError": (".orchestrator", "OrchestratorError"),
    "IdempotencyError": (".orchestrator", "IdempotencyError"),
    "ReplayBatch": (".learner", "ReplayBatch"),
    "ReplayBuffer": (".learner", "ReplayBuffer"),
    "RunEvent": (".orchestrator", "RunEvent"),
    "RunPhase": (".orchestrator", "RunPhase"),
    "RunPlan": (".plan", "RunPlan"),
    "RunState": (".orchestrator", "RunState"),
    "RunStateMachine": (".orchestrator", "RunStateMachine"),
    "ShadowFixture": (".shadow", "ShadowFixture"),
    "ShadowIteration": (".shadow", "ShadowIteration"),
    "ShadowRun": (".shadow", "ShadowRun"),
    "TransitionError": (".orchestrator", "TransitionError"),
    "TransitionKey": (".orchestrator", "TransitionKey"),
    "PromotionPolicy": (".measurement", "PromotionPolicy"),
    "PromotionVerdict": (".measurement", "PromotionVerdict"),
    "build_fixture": (".plan", "build_fixture"),
    "publish_champion_manifest": (".publishing", "publish_champion_manifest"),
    "publish_champion_manifest_best_effort": (
        ".publishing",
        "publish_champion_manifest_best_effort",
    ),
    "Rating": (".measurement", "Rating"),
    "RunSpec": (".spec", "RunSpec"),
    "decide": (".measurement", "decide"),
    "expected_score": (".measurement", "expected_score"),
    "rate_inactive": (".measurement", "rate_inactive"),
    "rate_match": (".measurement", "rate_match"),
    "rate_player": (".measurement", "rate_player"),
    "read_events": (".events", "read_events"),
    "replay_event_records": (".orchestrator", "replay_event_records"),
    "run_shadow": (".shadow", "run_shadow"),
    "score_rate": (".measurement", "score_rate"),
    "sprt_bounds": (".measurement", "sprt_bounds"),
    "sprt_state": (".measurement", "sprt_state"),
    "trinomial_llr": (".measurement", "trinomial_llr"),
    "wdl_class_target": (".learner", "wdl_class_target"),
    "wdl_class_targets": (".learner", "wdl_class_targets"),
    "wdl_distribution": (".learner", "wdl_distribution"),
    "wdl_distributions": (".learner", "wdl_distributions"),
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
    "IdempotencyError",
    "Learner",
    "LearnerError",
    "LearnerExample",
    "MeasurementError",
    "OrchestratorError",
    "PromotionPolicy",
    "PromotionVerdict",
    "Rating",
    "ReplayBatch",
    "ReplayBuffer",
    "RunEvent",
    "RunPhase",
    "RunPlan",
    "RunSpec",
    "RunState",
    "RunStateMachine",
    "ShadowFixture",
    "ShadowIteration",
    "ShadowRun",
    "TransitionError",
    "TransitionKey",
    "build_fixture",
    "decide",
    "expected_score",
    "publish_champion_manifest",
    "publish_champion_manifest_best_effort",
    "rate_inactive",
    "rate_match",
    "rate_player",
    "read_events",
    "replay_event_records",
    "run_shadow",
    "score_rate",
    "sprt_bounds",
    "sprt_state",
    "trinomial_llr",
    "wdl_class_target",
    "wdl_class_targets",
    "wdl_distribution",
    "wdl_distributions",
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