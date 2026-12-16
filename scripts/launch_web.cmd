@echo off
setlocal

REM Web server launcher (FastAPI + built React client).
REM Binds to localhost by default; pass --lan to expose all interfaces.
set "ROOT=%~dp0.."
pushd "%ROOT%" || (
    echo [web] ERROR: cannot enter repository root "%ROOT%".
    exit /b 1
)
set "ROOT=%CD%"

for %%D in (data runs) do (
    if not exist "%%D\" mkdir "%%D" 2>nul
    if not exist "%%D\" (
        echo [web] ERROR: required directory "%ROOT%\%%D" is missing and could not be created.
        popd
        exit /b 1
    )
)

set "PYTHON=%ROOT%\.venv\Scripts\python.exe"
if not exist "%PYTHON%" (
    echo [web] ERROR: Python environment not found at "%PYTHON%".
    echo [web] Install uv, then run "uv sync" from "%ROOT%".
    popd
    exit /b 1
)
if not exist "%ROOT%\server\main.py" (
    echo [web] ERROR: FastAPI entrypoint missing: "%ROOT%\server\main.py".
    echo [web] Restore the server sources or update this launcher.
    popd
    exit /b 1
)

set "WEB_DIST=%ROOT%\web\dist"
if defined FSG_WEB_DIST set "WEB_DIST=%FSG_WEB_DIST%"
if not exist "%WEB_DIST%\index.html" (
    echo [web] ERROR: built React client not found at "%WEB_DIST%\index.html".
    echo [web] Run "npm --prefix web ci" then "npm --prefix web run build" from "%ROOT%".
    echo [web] For API-only development, use "uv run python scripts/serve.py" instead.
    popd
    exit /b 1
)

set "HOST=127.0.0.1"
set "LAN_MODE="
:parse_args
if "%~1"=="" goto args_done
if /i "%~1"=="--lan" (
    set "HOST=0.0.0.0"
    set "LAN_MODE=1"
    shift
    goto parse_args
)
echo [web] ERROR: unknown argument "%~1".
echo [web] Usage: scripts\launch_web.cmd [--lan]
popd
exit /b 1

:args_done
if defined LAN_MODE (
    echo [web] WARNING: LAN mode requested; listening on all interfaces at port 8000.
    echo [web] Use only on a trusted network; the API has no per-user authentication.
)

set "PYTHONPATH=%ROOT%"
if not defined FSG_WS_MAX_FRAME_BYTES set "FSG_WS_MAX_FRAME_BYTES=65536"
"%PYTHON%" -m uvicorn server.main:app --host "%HOST%" --port 8000 --ws-max-size "%FSG_WS_MAX_FRAME_BYTES%" --no-proxy-headers ^
  >> "%ROOT%\data\web.out.log" 2>> "%ROOT%\data\web.err.log"
set "EXIT_CODE=%ERRORLEVEL%"
popd
endlocal & exit /b %EXIT_CODE%