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
    assert "FSG_PROFILE" in text
    assert "night-v3" in text
    assert "NIGHT_V3_PROFILE" in text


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

def test_round9_rust_position_encoder_ort_and_readme() -> None:
    position = (ROOT / "gambit_core" / "src" / "position.rs").read_text(encoding="utf-8")
    assert "1-6 fields" in position
    assert "cleaned_castling" in position
    assert "white_king_ok" in position and "black_a8" in position
    encoder = (ROOT / "gambit_core" / "src" / "encoder.rs").read_text(encoding="utf-8")
    assert "given_field_count" in encoder
    assert "halfmove_mismatch" in encoder and "fullmove_mismatch" in encoder
    ort = (ROOT / "gambit_core" / "src" / "ort_eval.rs").read_text(encoding="utf-8")
    assert "None => ort::init()" not in ort
    assert "ONNX Runtime shared library not found" in ort
    assert "probe_onnxruntime_package" in ort
    assert "libonnxruntime.so" in ort and "libonnxruntime.dylib" in ort
    readme = (ROOT / "README.md").read_text(encoding="utf-8")
    assert "--features onnx" in readme
    assert "FSG_REQUIRE_ORT=1" in readme
    assert "ORT_DYLIB_PATH" in readme


def test_round9_backup_copy_streams_states_checkpoints_and_run_id() -> None:
    text = (ROOT / "scripts" / "backup_run.ps1").read_text(encoding="utf-8")
    # Temp stream closes before hashing/reopening it on Windows.
    assert text.index("Get-Sha256 $temp") > text.index("$targetStream.Dispose()")
    assert "source = $Source; bytes = $dst.Length" in text
    # Numeric state parsing + newest buffered state retention.
    assert "function ConvertTo-StateFileInfo" in text
    assert "^state-(\\d+)(?:_(\\d+))?(-nobuf)?$" in text
    assert "Buffered" in text
    assert "Sort-Object Step, Sequence, Name" in text
    # Champion checkpoints from other runs are namespaced, never colliding.
    assert "function Get-CheckpointBackupName" in text
    assert "checkpointDestinationSources" in text
    assert "checkpoint backup name collision" in text
    assert "__{1}-{2}{3}" in text
    # RunId rejects trailing dots and Windows reserved device names.
    assert "EndsWith('.')" in text
    assert "CON|PRN|AUX|NUL|COM[1-9]|LPT[1-9]" in text
    assert "Assert-ChildPath" in text


def test_round9_manual_promotion_and_restore_publish_manifest_and_sigma() -> None:
    promote = (ROOT / "scripts" / "promote_from_match.py").read_text(encoding="utf-8")
    assert "publish_champion_manifest_best_effort" in promote
    assert "default_artifacts_root()" in promote
    assert "default_channel()" in promote
    assert "regime=target.parent.name" in promote
    assert "glicko=payload[\"glicko\"]" in promote
    restore = (ROOT / "scripts" / "restore_champion.py").read_text(encoding="utf-8")
    assert "publish_champion_manifest_best_effort" in restore
    assert "regime=target_dir.name" in restore
    assert "glicko=payload[\"glicko\"]" in restore
    assert "--glicko-sigma" in restore
    assert '"sigma": float(glicko_sigma)' in restore
    assert "_load_state_metadata" in restore
    assert "torch.load(states[-1]" not in restore
    assert "weights_only=True" in restore  # checkpoint load only, not state
    assert "_restricted_pickle_load" in restore
    assert "_state_meta_path" in restore


def test_round9_watchdog_feeder_script_guards() -> None:
    watchdog = (ROOT / "scripts" / "watchdog.ps1").read_text(encoding="utf-8")
    assert "function Test-RepoRootedProcess" in watchdog
    assert "ParentProcessId" in watchdog
    assert "children" in watchdog
    assert "arbitrary uvicorn server.main:app elsewhere" in watchdog
    replay = (ROOT / "scripts" / "replay_latest_game.py").read_text(encoding="utf-8")
    assert "record must be a JSON object" in replay
    assert "bad fens/ucis" in replay
    assert "previous_game_no = game_no" in replay
    assert "no replayable finished games" in replay
    verify_gate = (ROOT / "scripts" / "verify_gate.py").read_text(encoding="utf-8")
    assert "args.games + (args.games % 2)" in verify_gate
    assert "args.games <= 0" in verify_gate
    assert "--sims must be > 0" in verify_gate
    assert "match.games == planned_games and match.games > 0" in verify_gate


def test_round9_bench_export_and_platform_scripts() -> None:
    bench_sf = (ROOT / "scripts" / "bench_sf.py").read_text(encoding="utf-8")
    assert "hashlib.sha256" in bench_sf
    assert "_stable_seed" in bench_sf
    assert "int.from_bytes(digest[:4]" in bench_sf
    assert "if not games:" in bench_sf
    assert "min(g[2] for g in games) + elo_gap(0.02)" in bench_sf
    assert "weakest rung played" in bench_sf
    batch = (ROOT / "scripts" / "bench_batch_search.py").read_text(encoding="utf-8")
    assert "def _mover_sign" in batch
    assert 'enumerate(game["examples"])' in batch
    assert "final * _mover_sign(game, index)" in batch
    puzzles = (ROOT / "scripts" / "bench_puzzles.py").read_text(encoding="utf-8")
    assert "def parse_puzzle_row" in puzzles
    assert "board, moves = parse_puzzle_row(puzzle)" in puzzles
    export = (ROOT / "scripts" / "export_onnx.py").read_text(encoding="utf-8")
    assert "_replace_staged_outputs" in export
    assert ".resolve() == default_model_path" in export
    stream = (ROOT / "scripts" / "verify_journal_stream.py").read_text(encoding="utf-8")
    assert "invalid JSON" in stream
    assert "event must be a JSON object" in stream
    assert "plies != 0" in stream
    assert "Aborted/failed slot" in stream
    labels = (ROOT / "scripts" / "gen_sf_labels.py").read_text(encoding="utf-8")
    assert "FULL_SKILL = 20" in labels
    assert "_normalize_skill" in labels
    assert "_resolve_strong_side" in labels
    assert "strong_side = _resolve_strong_side(args.skill, args.skill_black)" in labels
    warm = (ROOT / "scripts" / "warmstart_v2.py").read_text(encoding="utf-8")
    assert "os.replace(tmp, dst)" in warm
    assert "os.fsync(handle.fileno())" in warm
    search_bench = (ROOT / "scripts" / "bench_search_backends.py").read_text(encoding="utf-8")
    assert "statistics.median(rounds) / searches" in search_bench
    worker = (ROOT / "scripts" / "rust_worker.py").read_text(encoding="utf-8")
    assert 'getattr(os, "add_dll_directory", None)' in worker
    assert "libonnxruntime.so" in worker and "libonnxruntime.dylib" in worker
    assert "ort_dylib_path" in worker
    assert "_find_dylib_in_dir" in worker
    selfplay = (ROOT / "scripts" / "bench_selfplay_backends.py").read_text(encoding="utf-8")
    assert 'os.environ["GAMBIT_ORT_CUDA"] = "0"' in selfplay
    assert "ort_dylib_path" in selfplay
    assert "_find_dylib_in_dir" in selfplay
    assert "used_cuda" in selfplay


def test_round9_ci_real_backup_smoke() -> None:
    text = (ROOT / ".github" / "workflows" / "ci.yml").read_text(encoding="utf-8")
    assert "Backup non-dry-run smoke test" in text
    assert "python -m venv" in text
    assert "PRAGMA quick_check" in text
    assert "checkpoint manifest entries are not uniquely namespaced" in text
    assert "old state was not pruned" in text
    assert "smoke-run." in text


def test_round10_rust_ops_hardening_contracts() -> None:
    mcts = (ROOT / "gambit_core" / "src" / "mcts.rs").read_text(encoding="utf-8")
    assert "n.visit_count.max(1) as f64" in mcts
    assert "c.ln() / temperature" in mcts and "max_logit" in mcts
    assert "batch_one_varied_values_match_sequential_reference" in mcts
    selfplay = (ROOT / "gambit_core" / "src" / "selfplay.rs").read_text(encoding="utf-8")
    assert "result.visit_counts_raw" in selfplay
    position = (ROOT / "gambit_core" / "src" / "position.rs").read_text(encoding="utf-8")
    assert "crate_ep_consistent" in position
    assert "crate_ep_field" in position
    ort = (ROOT / "gambit_core" / "src" / "ort_eval.rs").read_text(encoding="utf-8")
    assert "versioned_dylib_key" in ort
    assert "probe_python_sys_onnxruntime" in ort
    worker = (ROOT / "scripts" / "rust_worker.py").read_text(encoding="utf-8")
    assert "_dylib_version_key" in worker
    assert "_preload_posix_libs" in worker
    backup = (ROOT / "scripts" / "backup_run.ps1").read_text(encoding="utf-8")
    assert "backup destination must not overlap the source tree" in backup
    assert "backup destination must not equal or contain the live run" in backup
    assert ".meta.json" in backup
    restore = (ROOT / "scripts" / "restore_champion.py").read_text(encoding="utf-8")
    assert "_MAX_LEGACY_PICKLE_BYTES" in restore
    assert "archive.open(info)" in restore
    watchdog = (ROOT / "scripts" / "watchdog.ps1").read_text(encoding="utf-8")
    assert "runMetaCandidates" in watchdog
    assert "identity_reset" in watchdog
    journal = (ROOT / "server" / "journal.py").read_text(encoding="utf-8")
    assert '"source": source' in journal
    telemetry = (ROOT / "server" / "telemetry.py").read_text(encoding="utf-8")
    assert "Slot identity is (run_id, source, game)" in telemetry
    smoke = (ROOT / "scripts" / "smoke_rust_backend.py").read_text(encoding="utf-8")
    assert "_HistoryFreeV1Evaluator" in smoke
    assert "search_counts" in smoke
    assert 'search_backend="rust"' in smoke
    verify_gate = (ROOT / "scripts" / "verify_gate.py").read_text(encoding="utf-8")
    assert "requires_history" in verify_gate
    promote = (ROOT / "scripts" / "promote_from_match.py").read_text(encoding="utf-8")
    assert "_same_ledger_match" in promote
    bench_sf = (ROOT / "scripts" / "bench_sf.py").read_text(encoding="utf-8")
    assert "golden-section" in bench_sf
    assert "game_rng" in bench_sf
    u1 = (ROOT / "scripts" / "bench_u1_ablation.py").read_text(encoding="utf-8")
    assert "out_path.parent.mkdir(parents=True, exist_ok=True)" in u1
    puzzles = (ROOT / "scripts" / "bench_puzzles.py").read_text(encoding="utf-8")
    assert "parse_failures" in puzzles
    assert "runtime error on puzzle" in puzzles
    selfplay_backends = (ROOT / "scripts" / "bench_selfplay_backends.py").read_text(encoding="utf-8")
    assert "_dylib_version_key" in selfplay_backends
    assert "python_plies_hr" in selfplay_backends
    batch = (ROOT / "scripts" / "bench_batch_search.py").read_text(encoding="utf-8")
    assert 'getattr(os, "add_dll_directory", None)' in batch
    assert "_preload_posix_libs" in batch
    labels = (ROOT / "scripts" / "gen_sf_labels.py").read_text(encoding="utf-8")
    assert "max(0, min(FULL_SKILL, int(skill)))" in labels
    stream = (ROOT / "scripts" / "verify_journal_stream.py").read_text(encoding="utf-8")
    assert "_live_contract_errors" in stream
    assert "malformed field" in stream
    ci = (ROOT / ".github" / "workflows" / "ci.yml").read_text(encoding="utf-8")
    assert "state-000002_000001.pt.meta.json" in ci
    assert "restore_champion sidecar metadata smoke" in ci
