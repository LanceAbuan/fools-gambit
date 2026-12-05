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
if not exist "%ROOT%\scripts\train.py" (
    echo [trainer] ERROR: training entrypoint missing: "%ROOT%\scripts\train.py".
    echo [trainer] Restore the training sources or update this launcher.
    popd
    exit /b 1
)

set "PYTHONPATH=%ROOT%"
set "RUN_ID=second-light-v2"
REM A new process must not inherit the previous run's terminal heartbeat:
REM publish a fresh "launching" beat so the watchdog can distinguish a new
REM start from a completed run or a process that failed before its first beat.
"%PYTHON%" -c "import json,time,pathlib; pathlib.Path(r'%ROOT%\data\trainer_heartbeat.json').write_text(json.dumps({'ts': time.time(), 'run_id': '%RUN_ID%', 'stage': 'launching', 'iteration': 0, 'step': 0, 'games': 0}))"
"%PYTHON%" "%ROOT%\scripts\train.py" ^
  --profile night-v2 --regime scratch ^
  --run-id "%RUN_ID%" --resume "%RUN_ID%" ^
  --runs-dir "%ROOT%\runs" --data-dir "%ROOT%\data" ^
  >> "%ROOT%\data\train.out.log" 2>> "%ROOT%\data\train.err.log"
set "EXIT_CODE=%ERRORLEVEL%"
popd
endlocal & exit /b %EXIT_CODE%