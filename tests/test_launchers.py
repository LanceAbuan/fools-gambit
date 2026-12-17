"""Static launcher contracts (OPS-001/OPS-003).

These scripts are not executed in CI, but their safety-critical defaults are
part of the deployment contract: loopback unless --lan, and a fresh heartbeat
before the trainer process starts.
"""
from __future__ import annotations

from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def test_web_launcher_defaults_to_loopback_with_explicit_lan_opt_in() -> None:
    text = (ROOT / "scripts" / "launch_web.cmd").read_text(encoding="utf-8")
    assert 'set "HOST=127.0.0.1"' in text
    assert 'set "HOST=0.0.0.0"' in text
    assert "--lan" in text
    assert '--host "%HOST%"' in text


def test_trainer_launcher_publishes_a_launching_heartbeat() -> None:
    text = (ROOT / "scripts" / "launch_trainer.cmd").read_text(encoding="utf-8")
    assert "trainer_heartbeat.json" in text
    assert "stage='launching'" in text
    assert "FSG_HEARTBEAT_PATH" in text
    assert 'FSG_RUN_ID' in text
    assert 'set "RUN_ID=%FSG_RUN_ID%"' in text
    assert "scripts\\launch_night.py" in text
    assert "if errorlevel 1" in text
    night = (ROOT / "scripts" / "launch_night.py").read_text(encoding="utf-8")
    assert 'os.environ.get("FSG_RUN_ID"' in night
    assert "resume=True" in night


def test_backup_covers_checkpoints_and_sqlite_archive() -> None:
    text = (ROOT / "scripts" / "backup_run.ps1").read_text(encoding="utf-8")
    assert "'night-v2-2026-12-09d'" in text
    assert "checkpoints" in text
    assert "gambit.db" in text
    assert "src.backup(dst)" in text
    assert "PRAGMA quick_check" in text
    assert "FSG_ARCHIVE_DB" in text
    assert "FSG_RUN_ID" in text
    # Champion checkpoints from both pointers are copied and exempt from the
    # rolling checkpoint retention prune.
    assert "protectedCheckpointNames" in text
    assert "keepCheckpointNames" in text
    assert "run.json" in text
    assert "Assert-ChildPath" in text
    assert "FoolsGambitBackup-" in text
    assert "TransformBlock" in text


def test_watchdog_logs_off_the_return_stream_and_skips_python_fleet() -> None:
    text = (ROOT / "scripts" / "watchdog.ps1").read_text(encoding="utf-8")
    assert "Write-Host $line" in text
    assert "Write-Output $line" not in text
    assert "useRustFleet" in text
    assert "selfplay_backend" in text
    assert "import sys; from training.rust_workers import prune_processed_games" in text


def test_watchdog_supervises_current_and_legacy_trainer_entrypoints() -> None:
    text = (ROOT / "scripts" / "watchdog.ps1").read_text(encoding="utf-8")
    assert "*scripts\\launch_night.py*" in text
    assert "*scripts/train.py*" in text
    assert "*scripts\\bench_train.py*" not in text


def test_fleet_and_feeder_launchers_use_configurable_run_id() -> None:
    for name in ("launch_fleet.cmd", "launch_feeder.cmd"):
        text = (ROOT / "scripts" / name).read_text(encoding="utf-8")
        assert "FSG_RUN_ID" in text
        assert "runs\\scratch\\%FSG_RUN_ID%" in text
        assert "second-light-v2" not in text


def test_fleet_and_feeder_refuse_python_selfplay_runs() -> None:
    for name in ("launch_fleet.cmd", "launch_feeder.cmd"):
        text = (ROOT / "scripts" / name).read_text(encoding="utf-8")
        assert "effective_profile" in text
        assert "selfplay_backend" in text
        assert "python self-play backend" in text
    for name in ("run_rust_workers.py", "replay_latest_game.py"):
        text = (ROOT / "scripts" / name).read_text(encoding="utf-8")
        assert "effective_profile" in text
        assert "selfplay_backend" in text
        assert "run_uses_python_backend" in text


def test_watchdog_scopes_processes_mutex_feeders_and_log_rotation() -> None:
    text = (ROOT / "scripts" / "watchdog.ps1").read_text(encoding="utf-8")
    assert "ExecutablePath.StartsWith($rootPrefix" in text
    assert "Global\\FoolsGambitWatchdog-" in text
    assert "SHA256" in text
    assert "watchdog.feeder.json" in text
    assert "backoffSeconds" in text
    assert "alive_observations" in text
    assert "Move-Item -LiteralPath $tmpLog -Destination $Log -Force" in text


def test_backup_respects_explicit_runid_and_logs_off_return_stream() -> None:
    text = (ROOT / "scripts" / "backup_run.ps1").read_text(encoding="utf-8")
    assert "$PSBoundParameters.ContainsKey('RunId')" in text
    assert "Write-Output $line" not in text


def test_night_launcher_defaults_within_validated_parallel_cap() -> None:
    text = (ROOT / "scripts" / "launch_night.py").read_text(encoding="utf-8")
    assert 'FSG_PARALLEL_GAMES", 32' in text
    assert 'FSG_PARALLEL_GAMES    concurrent self-play games (default: 32)' in text


def test_backup_script_verifies_copies_and_fails_closed() -> None:
    text = (ROOT / "scripts" / "backup_run.ps1").read_text(encoding="utf-8")
    assert "Get-FileHash" in text
    assert "hash mismatch" in text
    assert "DryRun" in text
    assert "catch" in text
    assert "exit 1" in text
    # Dangling champion pointers and missing configured archives are hard errors.
    assert "champion checkpoint missing" in text
    assert "pointer has no checkpoint_path" in text
    assert "configured FSG_ARCHIVE_DB not found" in text
    assert "configured archive_db_path not found" in text
    # Checkpoints resolve from the copied pointer snapshot, not a live re-read.
    assert "$pointerInfo.Backup" in text


def test_watchdog_keeps_run_identity_durability_and_completion_guards() -> None:
    text = (ROOT / "scripts" / "watchdog.ps1").read_text(encoding="utf-8")
    assert "function Start-Hidden([string]$CmdPath, [string]$RunId = '')" in text
    assert "Start-Hidden $trainerCmd $missingRunId" in text
    assert "Start-Hidden $fleetCmd $activeRunId" in text
    assert "Start-Hidden $feederCmd $activeRunId" in text
    assert "Clear-TrainerRunState" in text
    assert "$runCompleted" in text
    assert "*serve.py*" in text
    assert "Test-RepoOwnedProcess" in text
    assert "active run id is missing/corrupt" in text
    assert "feeder_heartbeat" in text


def test_backup_copies_are_atomic() -> None:
    text = (ROOT / "scripts" / "backup_run.ps1").read_text(encoding="utf-8")
    assert "Move-Atomic" in text
    assert "[System.IO.File]::Replace" in text
    assert ".tmp" in text


def test_watchdog_uses_liveness_and_real_progress() -> None:
    text = (ROOT / "scripts" / "watchdog.ps1").read_text(encoding="utf-8")
    assert "/api/health/live" in text
    assert "AbandonedMutexException" in text
    assert "finally" in text
    # Watchdog staleness follows real progress, not the self-refreshing ts.
    assert "progress_ts" in text
    # A crashing process writes logs too; log mtime must not reset the budget.
    assert "(Get-Item $logPath).LastWriteTime -gt (Get-Item $counterPath).LastWriteTime" not in text
    # Prune the low drive's actual run spools, not a hardcoded run path.
    assert "Get-PSDrive -PSProvider FileSystem" in text
    assert "runs\\*\\*\\spool" in text


def test_ci_exercises_onnx_and_windows_scripts() -> None:
    text = (ROOT / ".github" / "workflows" / "ci.yml").read_text(encoding="utf-8")
    assert "--features onnx" in text
    assert "FSG_REQUIRE_ORT=1" in text
    assert "windows-latest" in text
    assert "Parser]::ParseFile" in text
    assert "cargo test --manifest-path gambit_core/Cargo.toml --features onnx" in text
    assert "cargo clippy --manifest-path gambit_core/Cargo.toml --features onnx" in text
    assert "ORT_DYLIB_PATH" in text
    assert "branches: [main, staging]" in text
    assert "shell: powershell" in text
    assert "Backup dry-run smoke test" in text
    pyproject = (ROOT / "gambit_core" / "pyproject.toml").read_text(encoding="utf-8")
    assert "--features onnx" in pyproject


def test_watchdog_round5_stage_timeout_run_scoping_and_tree_kill() -> None:
    text = (ROOT / "scripts" / "watchdog.ps1").read_text(encoding="utf-8")
    # Bounded collect waits are tolerated via collect_timeout_s; stage_ts keeps
    # the anchor fixed across starved retries so endless starvation trips.
    assert "collect_timeout_s" in text
    assert "stage_ts" in text
    assert "$staleLimitMinutes" in text
    # Fleet/feeder supervision is run-scoped and cleaned up on completion.
    assert "function Get-ScopedProcs" in text
    assert "Get-ScopedProcs '*run_rust_workers*' $activeRunId" in text
    assert "if ($runCompleted)" in text
    assert "completedFleet" in text
    assert "completedFeeder" in text
    assert "Save-FleetState 0 $activeRunId" in text
    assert "Save-FeederState 0 0 0 $activeRunId" in text
    # ALERT_FLEET is consumed before the fleet/feeder completion guard.
    assert text.index("ALERT_FLEET consumed") < text.index("if ($runCompleted)")
    # State files carry run_id and are written atomically; missing/corrupt
    # watchdog state still resets per-run restart state.
    assert "run_id = $RunId" in text
    assert "Write-TextAtomic $WatchdogStatePath" in text
    assert "watchdog state missing/corrupt" in text
    # Web restart kills the uvicorn reload child tree / port owner.
    assert "taskkill.exe" in text
    assert "Get-NetTCPConnection" in text
    assert "spawn_main" in text


def test_backup_round5_atomic_replace_and_staged_publication() -> None:
    text = (ROOT / "scripts" / "backup_run.ps1").read_text(encoding="utf-8")
    assert "[System.IO.File]::Replace($Source, $Target, $backup)" in text
    assert "[System.IO.File]::Replace($Source, $Target, $null)" not in text
    assert "stagedPublishes" in text
    assert ".staged" in text
    assert "staged backup artifact missing before publish" in text
    # Pointers/DB are published only after the state copies loop verifies.
    assert text.index("staged backup artifact missing before publish") > text.index(
        "$states = Get-ChildItem"
    )
    # Retention pruning happens only after the new manifest is published.
    assert text.index("$oldStates =") > text.index(
        "Move-Atomic $manifestTemp $manifestPath"
    )
    # Destination pointer snapshots keep their referenced checkpoints protected.
    assert "$destinationProtectedNames" in text
    # Backup destination is run-namespaced; prune sorts numerically and keeps
    # every artifact referenced by the current manifest.
    assert "$Dest = Join-Path $Destination $RunId" in text
    assert "$keepStateNames" in text
    assert "Sort-Object Step, Games, Name" in text


def test_rust_worker_salt_and_ort_flat_dylib_lookup() -> None:
    worker = (ROOT / "scripts" / "rust_worker.py").read_text(encoding="utf-8")
    assert "secrets.randbelow(1_000_003)" in worker
    assert "int(time.time()) % 1_000_003" not in worker
    ort = (ROOT / "gambit_core" / "src" / "ort_eval.rs").read_text(encoding="utf-8")
    assert "for name in names {" in ort
    assert "join(names[0])" not in ort