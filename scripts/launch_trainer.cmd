@echo off
setlocal

REM Trainer launcher for the configured long-running run.
set "ROOT=%~dp0.."
pushd "%ROOT%" || (
    echo [trainer] ERROR: cannot enter repository root "%ROOT%".
    exit /b 1
)
set "ROOT=%CD%"

for %%D in (data runs) do (
    if not exist "%%D\" mkdir "%%D" 2>nul
    if not exist "%%D\" (
        echo [trainer] ERROR: required directory "%ROOT%\%%D" is missing and could not be created.
        popd
        exit /b 1
    )
)

set "PYTHON=%ROOT%\.venv\Scripts\python.exe"
if not exist "%PYTHON%" (
    echo [trainer] ERROR: Python environment not found at "%PYTHON%".
    echo [trainer] Install uv, then run "uv sync" from "%ROOT%".
    popd
    exit /b 1
)
if not exist "%ROOT%\scripts\launch_night.py" (
    echo [trainer] ERROR: training entrypoint missing: "%ROOT%\scripts\launch_night.py".
    echo [trainer] Restore the training sources or update this launcher.
    popd
    exit /b 1
)

set "PYTHONPATH=%ROOT%"
if not defined FSG_RUN_ID set "FSG_RUN_ID=night-v2-2026-12-09d"
set "RUN_ID=%FSG_RUN_ID%"
REM A new process must not inherit the previous run's terminal heartbeat:
REM publish a fresh "launching" beat so the watchdog can distinguish a new
REM start from a completed run or a process that failed before its first beat.
REM Pass paths/run id through env and use the atomic heartbeat helper.
set "FSG_HEARTBEAT_PATH=%ROOT%\data\trainer_heartbeat.json"
"%PYTHON%" -c "import os; from pathlib import Path; from training.heartbeat import write_heartbeat; write_heartbeat(Path(os.environ['FSG_HEARTBEAT_PATH']), run_id=os.environ['RUN_ID'], stage='launching', iteration=0, step=0, games=0)"
if errorlevel 1 (
    echo [trainer] ERROR: could not publish launching heartbeat.
    popd
    exit /b 1
)
"%PYTHON%" "%ROOT%\scripts\launch_night.py" ^
  >> "%ROOT%\data\train.out.log" 2>> "%ROOT%\data\train.err.log"
set "EXIT_CODE=%ERRORLEVEL%"
popd
endlocal & exit /b %EXIT_CODE%