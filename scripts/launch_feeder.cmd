@echo off
setlocal

REM Live-board feeder launcher (replays finished games to /watch).
set "ROOT=%~dp0.."
pushd "%ROOT%" || (
    echo [feeder] ERROR: cannot enter repository root "%ROOT%".
    exit /b 1
)
set "ROOT=%CD%"

for %%D in (data runs) do (
    if not exist "%%D\" mkdir "%%D" 2>nul
    if not exist "%%D\" (
        echo [feeder] ERROR: required directory "%ROOT%\%%D" is missing and could not be created.
        popd
        exit /b 1
    )
)

set "PYTHON=%ROOT%\.venv\Scripts\python.exe"
if not exist "%PYTHON%" (
    echo [feeder] ERROR: Python environment not found at "%PYTHON%".
    echo [feeder] Install uv, then run "uv sync" from "%ROOT%".
    popd
    exit /b 1
)
if not exist "%ROOT%\scripts\replay_latest_game.py" (
    echo [feeder] ERROR: feeder entrypoint missing: "%ROOT%\scripts\replay_latest_game.py".
    echo [feeder] Restore the feeder sources or update this launcher.
    popd
    exit /b 1
)

if not defined FSG_RUN_ID set "FSG_RUN_ID=night-v2-2026-12-09d"
set "RUN_ROOT=%ROOT%\runs\scratch\%FSG_RUN_ID%"
REM The feeder only serves the rust_workers backend. Refuse to start against
REM a Python self-play run (the current night-v2 tuning).
"%PYTHON%" -c "import json,sys; from pathlib import Path; p=Path(sys.argv[1]); raw=p.read_text(encoding='utf-8') if p.is_file() else ''; data=json.loads(raw) if raw else {}; profile=data.get('effective_profile') if isinstance(data,dict) else None; backend=profile.get('selfplay_backend') if isinstance(profile,dict) else None; sys.exit(0 if backend == 'rust_workers' else 1)" "%RUN_ROOT%\run.json"
if errorlevel 1 (
    echo [feeder] ERROR: run "%FSG_RUN_ID%" is not a rust_workers run (python self-play backend or missing/unreadable run.json metadata); the feeder is not used.
    popd
    exit /b 1
)
set "PROCESSED_DIR=%RUN_ROOT%\spool\inbox\processed"
if not exist "%PROCESSED_DIR%\" (
    echo [feeder] ERROR: processed spool directory not found: "%PROCESSED_DIR%".
    echo [feeder] Start the trainer and fleet, then wait for at least one finished game.
    popd
    exit /b 1
)

set "PYTHONPATH=%ROOT%"
"%PYTHON%" "%ROOT%\scripts\replay_latest_game.py" ^
  --processed "%PROCESSED_DIR%" ^
  --journal "%ROOT%\data\train_log.jsonl" ^
  --run-id "%FSG_RUN_ID%" ^
  >> "%ROOT%\data\feeder.out.log" 2>> "%ROOT%\data\feeder.err.log"
set "EXIT_CODE=%ERRORLEVEL%"
popd
endlocal & exit /b %EXIT_CODE%