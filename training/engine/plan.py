"""Opt-in run planning (Phase F).

The opt-in CLI (``scripts/train_engine.py``) builds an engine-native run
plan and the corresponding shadow fixture from plain parameters. Planning
is deterministic and torch-free: the same plan always produces the same
fixture, so a future opt-in trainer can rehearse the run before any real
training is wired. ``run_training`` remains the default path.
"""
from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass

from .orchestrator import OrchestratorError
from .shadow import ShadowFixture, ShadowIteration

__all__ = ["RunPlan", "build_fixture"]


def _digest(payload: object) -> str:
    canonical = json.dumps(payload, sort_keys=True, separators=(",", ":"), ensure_ascii=False)
    return f"sha256:{hashlib.sha256(canonical.encode('utf-8')).hexdigest()}"


@dataclass(frozen=True, slots=True)
class RunPlan:
    """A deterministic plan for one engine run (no training attached)."""

    run_id: str
    iterations: int
    games_per_iteration: int
    seed: int

    def __post_init__(self) -> None:
        if not isinstance(self.run_id, str) or not self.run_id.strip():
            raise OrchestratorError("run_id must be a non-empty string")
        for name in ("iterations", "games_per_iteration", "seed"):
            value = getattr(self, name)
            if isinstance(value, bool) or not isinstance(value, int):
                raise OrchestratorError(f"{name} must be an integer")
        if self.iterations < 1:
            raise OrchestratorError("iterations must be at least 1")
        if self.games_per_iteration < 0:
            raise OrchestratorError("games_per_iteration must be non-negative")

    def to_dict(self) -> dict[str, object]:
        return {
            "run_id": self.run_id,
            "iterations": self.iterations,
            "games_per_iteration": self.games_per_iteration,
            "seed": self.seed,
        }

    @classmethod
    def from_dict(cls, data: object) -> RunPlan:
        if not isinstance(data, dict) or set(data) != {
            "run_id", "iterations", "games_per_iteration", "seed"
        }:
            raise OrchestratorError("plan must be an object with run_id, iterations, "
                                    "games_per_iteration, seed")
        return cls(
            run_id=data["run_id"],
            iterations=data["iterations"],
            games_per_iteration=data["games_per_iteration"],
            seed=data["seed"],
        )

    @property
    def digest(self) -> str:
        return _digest(self.to_dict())


def build_fixture(plan: RunPlan) -> ShadowFixture:
    """Expand a plan into the per-iteration fixture the shadow runner replays."""

    iterations = []
    for index in range(plan.iterations):
        iterations.append(
            ShadowIteration(
                games=plan.games_per_iteration,
                games_digest=_digest(
                    {
                        "run_id": plan.run_id,
                        "iteration": index,
                        "games": plan.games_per_iteration,
                        "seed": plan.seed,
                    }
                ),
                train_artifact=_digest(
                    {"plan": plan.digest, "iteration": index, "kind": "train"}
                ),
                checkpoint_artifact=_digest(
                    {"plan": plan.digest, "iteration": index, "kind": "checkpoint"}
                ),
                eval_payload={"seed": plan.seed, "iteration": index},
            )
        )
    return ShadowFixture(run_id=plan.run_id, iterations=tuple(iterations))