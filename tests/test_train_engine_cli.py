"""Subprocess tests for the opt-in engine CLI (Phase F, slice F-1)."""
from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
SCRIPT = REPO_ROOT / "scripts" / "train_engine.py"


def run_cli(*args: str) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        [sys.executable, str(SCRIPT), *args],
        cwd=REPO_ROOT,
        capture_output=True,
        text=True,
        timeout=60,
        check=False,
    )


def test_cli_refuses_without_opt_in():
    result = run_cli("--dry-run")
    assert result.returncode == 2
    assert "opt-in" in result.stderr


def test_cli_dry_run_prints_deterministic_plan():
    args = (
        "--engine-v2",
        "--dry-run",
        "--run-id",
        "cli-plan",
        "--iterations",
        "2",
        "--games-per-iteration",
        "3",
        "--seed",
        "5",
    )
    first = run_cli(*args)
    second = run_cli(*args)
    assert first.returncode == 0, first.stderr
    assert first.stdout == second.stdout
    payload = json.loads(first.stdout)
    assert payload["plan"] == {
        "run_id": "cli-plan",
        "iterations": 2,
        "games_per_iteration": 3,
        "seed": 5,
    }
    assert len(payload["fixture"]["iterations"]) == 2
    assert payload["fixture"]["iterations"][1]["eval"] == {"iteration": 1, "seed": 5}


def test_cli_rejects_invalid_plan():
    result = run_cli("--engine-v2", "--dry-run", "--iterations", "0")
    assert result.returncode == 2
    assert "invalid plan" in result.stderr


def test_cli_engine_v2_without_dry_run_requires_launch():
    result = run_cli("--engine-v2")
    assert result.returncode == 2
    assert "--launch" in result.stderr


def test_cli_launch_runs_opt_in_training(tmp_path):
    result = run_cli(
        "--engine-v2",
        "--launch",
        "--profile",
        "smoke",
        "--run-id",
        "cli-launch",
        "--iterations",
        "1",
        "--base-dir",
        str(tmp_path / "runs"),
        "--data-dir",
        str(tmp_path / "data"),
    )
    assert result.returncode == 0, result.stderr
    summary = json.loads(result.stdout)
    assert summary["run_id"] == "cli-launch"
    assert summary["iterations_completed"] == 1
    assert summary["checkpoints"] == ["ckpt-000002-0002"]
    assert summary["steps"] > 0
    assert (tmp_path / "runs" / "scratch" / "cli-launch" / "checkpoints").is_dir()