@echo off
setlocal

REM Worker fleet launcher (CUDA EP + leaf batching).
set "ROOT=%~dp0.."
pushd "%ROOT%" || (
    echo [fleet] ERROR: cannot enter repository root "%ROOT%".
    exit /b 1
)
set "ROOT=%CD%"

for %%D in (data runs) do (
    if not exist "%%D\" mkdir "%%D" 2>nul
    if not exist "%%D\" (
        echo [fleet] ERROR: required directory "%ROOT%\%%D" is missing and could not be created.
        popd
        exit /b 1
    )
)

set "PYTHON=%ROOT%\.venv\Scripts\python.exe"
if not exist "%PYTHON%" (
    echo [fleet] ERROR: Python environment not found at "%PYTHON%".
    echo [fleet] Install uv, then run "uv sync" from "%ROOT%".
    popd
    exit /b 1
)
if not exist "%ROOT%\scripts\run_rust_workers.py" (
    echo [fleet] ERROR: fleet entrypoint missing: "%ROOT%\scripts\run_rust_workers.py".
    echo [fleet] Restore the worker sources or update this launcher.
    popd
    exit /b 1
)
if not exist "%ROOT%\scripts\rust_worker.py" (
    echo [fleet] ERROR: worker entrypoint missing: "%ROOT%\scripts\rust_worker.py".
    echo [fleet] Restore the worker sources or update this launcher.
    popd
    exit /b 1
)

if not defined FSG_RUN_ID set "FSG_RUN_ID=night-v2-2026-12-09d"
set "RUN_ROOT=%ROOT%\runs\scratch\%FSG_RUN_ID%"
REM The Rust fleet only serves the rust_workers backend. Refuse to start
REM against a Python self-play run (the current night-v2 tuning).
"%PYTHON%" -c "import json,sys; from pathlib import Path; p=Path(sys.argv[1]); raw=p.read_text(encoding='utf-8') if p.is_file() else ''; data=json.loads(raw) if raw else {}; profile=data.get('effective_profile') if isinstance(data,dict) else None; backend=profile.get('selfplay_backend') if isinstance(profile,dict) else None; sys.exit(0 if backend == 'rust_workers' else 1)" "%RUN_ROOT%\run.json"
if errorlevel 1 (
    echo [fleet] ERROR: run "%FSG_RUN_ID%" is not a rust_workers run (python self-play backend or missing/unreadable run.json metadata); the Rust fleet is not used.
    popd
    exit /b 1
)
set "MODELS_DIR=%RUN_ROOT%\onnx"
set "SPOOL_DIR=%RUN_ROOT%\spool"
if not exist "%MODELS_DIR%\" (
    echo [fleet] ERROR: model directory not found: "%MODELS_DIR%".
    echo [fleet] Start the trainer first and wait for it to publish an ONNX model.
    popd
    exit /b 1
)
if not exist "%MODELS_DIR%\latest.json" (
    echo [fleet] ERROR: model pointer not found: "%MODELS_DIR%\latest.json".
    echo [fleet] Wait for the trainer's first ONNX export before starting the fleet.
    popd
    exit /b 1
)
if not exist "%SPOOL_DIR%\" mkdir "%SPOOL_DIR%" 2>nul
if not exist "%SPOOL_DIR%\" (
    echo [fleet] ERROR: spool directory "%SPOOL_DIR%" is missing and could not be created.
    popd
    exit /b 1
)

if not defined ORT_DYLIB_PATH set "ORT_DYLIB_PATH=%ROOT%\.venv\Lib\site-packages\onnxruntime\capi\onnxruntime.dll"
if not exist "%ORT_DYLIB_PATH%" (
    echo [fleet] ERROR: ONNX Runtime library not found: "%ORT_DYLIB_PATH%".
    echo [fleet] Run "uv sync", or set ORT_DYLIB_PATH to your onnxruntime.dll.
    popd
    exit /b 1
)

set "PYTHONPATH=%ROOT%"
"%PYTHON%" "%ROOT%\scripts\run_rust_workers.py" ^
  --workers 4 ^
  --models-dir "%MODELS_DIR%" ^
  --spool-dir "%SPOOL_DIR%" ^
  --sims 600 --max-plies 200 ^
  --forced-playouts --pcr-p-full 0.25 --pcr-start-ply 10 --pcr-fast-fraction 0.25 --pcr-fast-min 2 --soft-resign ^
  --search-batch 1 ^
  >> "%ROOT%\data\rust_workers.out.log" 2>> "%ROOT%\data\rust_workers.err.log"
set "EXIT_CODE=%ERRORLEVEL%"
popd
endlocal & exit /b %EXIT_CODE%