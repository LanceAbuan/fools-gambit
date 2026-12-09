"""Phase E, slice E-2: pipeline journal -> shadow fixture parity (CPU smoke).

Runs the tiny smoke profile, maps its recorded journal + checkpoints into
a ShadowFixture via the trainer-side bridge, and asserts the shadow run
reproduces the pipeline's iteration/artifact structure: per-iteration
game counts, content-addressed train/checkpoint artifacts, and a
completed run of the same length.
"""
from __future__ import annotations

import json
from pathlib import Path

from training.engine.orchestrator import RunPhase
from training.engine.shadow import SHADOW_PHASES, run_shadow
from training.pipeline import SMOKE_PROFILE, run_training
from training.shadow_parity import digest_bytes, fixture_from_journal


def _read_events(path: Path) -> list[dict[str, object]]:
    return [
        json.loads(line)
        for line in path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]


def test_smoke_run_replays_through_shadow(tmp_path):
    run_id = "shadow-parity"
    summary = run_training(
        SMOKE_PROFILE,
        run_id=run_id,
        base_dir=tmp_path / "runs",
        data_dir=tmp_path / "data",
    )
    events = _read_events(tmp_path / "data" / "train_log.jsonl")
    checkpoint_dir = tmp_path / "runs" / "scratch" / run_id / "checkpoints"
    checkpoint_bytes = {
        path.stem: path.read_bytes() for path in sorted(checkpoint_dir.glob("*.pt"))
    }
    assert checkpoint_bytes, "smoke run wrote no checkpoints"

    fixture = fixture_from_journal(run_id, events, checkpoint_bytes=checkpoint_bytes)
    assert len(fixture.iterations) == SMOKE_PROFILE.iterations
    assert sum(item.games for item in fixture.iterations) == summary.games_played
    assert all(item.games_digest.startswith("sha256:") for item in fixture.iterations)

    run = run_shadow(
        fixture,
        clock=lambda: 0.0,
        max_iterations=len(fixture.iterations),
    )
    assert run.state.phase is RunPhase.COMPLETED
    assert run.phase_sequence == SHADOW_PHASES * len(fixture.iterations)
    assert len(run.events) == 6 * len(fixture.iterations)

    # The iteration's recorded arena checkpoint file is the publish artifact.
    arena_tags = {
        int(event["iteration"]): str(event["checkpoint"])
        for event in events
        if event.get("kind") == "arena"
    }
    for index, tag in sorted(arena_tags.items()):
        assert run.state.artifact_for(f"{index}:publish") == digest_bytes(
            checkpoint_bytes[tag]
        )
    # Optimize artifact is the content-addressed metrics event (or absent).
    for index in range(len(fixture.iterations)):
        artifact = run.state.artifact_for(f"{index}:optimize")
        assert artifact == fixture.iterations[index].train_artifact
        if artifact is not None:
            assert artifact.startswith("sha256:")


def test_fixture_from_journal_rejects_missing_iterations():
    from training.engine.orchestrator import OrchestratorError

    try:
        fixture_from_journal("empty", [{"kind": "live"}])
    except OrchestratorError:
        return
    raise AssertionError("expected OrchestratorError for a journal with no iterations")