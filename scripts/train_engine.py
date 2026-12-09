"""Opt-in engine training path (Phase F): `python scripts/train_engine.py`.

The new engine path is opt-in only. Without ``--engine-v2`` this command
refuses to run; ``--dry-run`` prints the engine run plan + shadow
fixture; a real run additionally requires ``--launch`` (the owner-gated
Phase F approval). The actual training call is ``run_training(...,
replay_backend="engine")`` — the legacy pipeline stays the default
everywhere else.
"""
from __future__ import annotations

import argparse
import json
import sys
from dataclasses import replace
from pathlib import Path

# `python scripts/train_engine.py` puts scripts/ on sys.path, not the repo
# root — make `training` resolvable.
ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from training.engine.plan import RunPlan, build_fixture


def _profile(name: str):
    """Resolve a profile lazily so dry-runs stay torch-free."""

    from training.pipeline import NIGHT_PROFILE, NIGHT_V2_PROFILE, SMOKE_PROFILE

    profiles = {
        "smoke": SMOKE_PROFILE,
        "night": NIGHT_PROFILE,
        "night-v2": NIGHT_V2_PROFILE,
    }
    return profiles[name]


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Opt-in engine training path (Phase F)")
    parser.add_argument(
        "--engine-v2",
        action="store_true",
        help="explicitly opt in to the engine path (required)",
    )
    parser.add_argument(
        "--launch",
        action="store_true",
        help="actually run training (owner-gated; requires --engine-v2)",
    )
    parser.add_argument("--profile", choices=("smoke", "night", "night-v2"), default="smoke")
    parser.add_argument("--run-id", default=None)
    parser.add_argument("--iterations", type=int, default=None)
    parser.add_argument("--games-per-iteration", type=int, default=None)
    parser.add_argument("--seed", type=int, default=None)
    parser.add_argument("--base-dir", default="runs")
    parser.add_argument("--data-dir", default="data")
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="print the engine run plan + shadow fixture and exit",
    )
    args = parser.parse_args(argv)

    if not args.engine_v2:
        print(
            "the engine path is opt-in: pass --engine-v2 to build a plan "
            "(the default remains run_training)",
            file=sys.stderr,
        )
        return 2

    plan_iterations = args.iterations if args.iterations is not None else 2
    plan_games = args.games_per_iteration if args.games_per_iteration is not None else 2
    plan_seed = args.seed if args.seed is not None else 0
    try:
        plan = RunPlan(
            run_id=args.run_id or "engine-dry-run",
            iterations=plan_iterations,
            games_per_iteration=plan_games,
            seed=plan_seed,
        )
    except ValueError as exc:
        print(f"invalid plan: {exc}", file=sys.stderr)
        return 2

    fixture = build_fixture(plan)
    if args.dry_run:
        print(
            json.dumps(
                {"plan": plan.to_dict(), "fixture": fixture.to_dict()},
                indent=2,
                sort_keys=True,
            )
        )
        return 0

    if not args.launch:
        print(
            "the engine training path requires --launch (owner-gated); "
            "use --dry-run to inspect the plan",
            file=sys.stderr,
        )
        return 2

    # Lazy import: dry-run stays torch-free; launch pulls the pipeline.
    from training.pipeline import run_training

    profile = _profile(args.profile)
    overrides: dict[str, object] = {}
    if args.iterations is not None:
        overrides["iterations"] = args.iterations
    if args.games_per_iteration is not None:
        overrides["games_per_iteration"] = args.games_per_iteration
    if args.seed is not None:
        overrides["seed"] = args.seed
    if overrides:
        profile = replace(profile, **overrides)

    summary = run_training(
        profile,
        run_id=args.run_id,
        base_dir=args.base_dir,
        data_dir=args.data_dir,
        replay_backend="engine",
    )
    print(
        json.dumps(
            {
                "run_id": summary.run_id,
                "regime": summary.regime,
                "iterations_completed": summary.iterations_completed,
                "steps": summary.steps,
                "games_played": summary.games_played,
                "checkpoints": list(summary.checkpoints),
                "champion": summary.champion,
                "elo": summary.elo,
                "final_loss": summary.final_loss,
                "elapsed_seconds": round(summary.elapsed_seconds, 3),
                "resumed": summary.resumed,
            },
            indent=2,
            sort_keys=True,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())