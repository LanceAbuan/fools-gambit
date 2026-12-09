# Training engine contracts

This package is the CPU-safe foundation for the training-engine redesign. It is
intentionally independent of the live pipeline, PyTorch, and GPU runtimes.

## Modules

| Module | Purpose |
|---|---|
| `spec.py` | Versioned immutable run/model/search/data/gate specifications and content hashes |
| `rng.py` | Deterministic named/indexed random streams derived from a root seed |
| `events.py` | Versioned append-only event envelopes and validating JSONL reader |
| `artifacts.py` | Content-addressed artifact manifests, atomic writes, channel publication |
| `measurement.py` | Immutable gate evidence, Glicko-2/SPRT math, pure promotion decisions |
| `learner.py` | Replay/batch contracts, deterministic sampling, W/D/L targets, learner protocol |
| `orchestrator.py` | Pure event-sourced run state machine, idempotent transitions, artifact bindings |
| `publishing.py` | Best-effort champion manifest publication into the artifact store (plan §9 step 1) |

## Rules

- No imports from the live `training.pipeline`, `training.selfplay`, or
  `training.rust_workers` modules.
- No torch, CUDA, or GPU assumptions.
- Every public contract has tests.
- Schemas are versioned and reject unknown fields.
- Artifacts are immutable; channel updates are atomic.
- The existing trainer remains the default until an explicit migration gate.

## Tests

Run only the CPU-safe contract tests:

```sh
uv run pytest -q tests/test_engine_spec.py tests/test_engine_rng.py \
  tests/test_engine_artifacts.py tests/test_engine_events.py \
  tests/test_engine_measurement.py tests/test_engine_learner.py \
  tests/test_engine_orchestrator.py tests/test_engine_package.py
```

The package test also verifies that importing `training.engine` does not import
PyTorch or the live training pipeline.

## Relationship to the redesign plan

See `docs/plans/2026-12-06-training-engine-redesign.md`. These modules implement
Phase A (contracts and fixtures). They do not change production behavior and
are not imported by the live trainer.