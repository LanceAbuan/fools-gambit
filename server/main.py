"""FastAPI application factory."""
from __future__ import annotations

import asyncio
import logging
import shutil
from collections.abc import AsyncIterator, Awaitable
from contextlib import asynccontextmanager
from typing import cast

from fastapi import FastAPI, HTTPException, Request
from fastapi.encoders import jsonable_encoder
from fastapi.exception_handlers import request_validation_exception_handler
from fastapi.exceptions import RequestValidationError
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, JSONResponse
from fastapi.staticfiles import StaticFiles
from starlette.datastructures import Headers
from starlette.types import ASGIApp, Message, Receive, Scope, Send

from . import backfill, config, db, engine, model_server, reaper, stockfish, telemetry
from .api import analyze, games, play, train
from .api import stockfish as stockfish_api
from .config import ALLOWED_ORIGINS
from .ratelimit import TokenBucketRateLimit
from .ws import hub
from .ws import router as ws_router

log = logging.getLogger(__name__)

# Upper bound on any HTTP request body: every legitimate API body is small
# JSON (< 1 KB). Oversized payloads are rejected before FastAPI parses JSON or
# pydantic validates fields on the event loop.
MAX_REQUEST_BODY_BYTES = 16 * 1024


class RequestBodyLimitMiddleware:
    """ASGI middleware rejecting HTTP bodies above ``MAX_REQUEST_BODY_BYTES`` (413)."""

    def __init__(self, app: ASGIApp) -> None:
        self.app = app

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        if scope["type"] != "http":
            await self.app(scope, receive, send)
            return
        declared = Headers(scope=scope).get("content-length")
        if declared is not None:
            try:
                if int(declared) > MAX_REQUEST_BODY_BYTES:
                    await self._reject(scope, receive, send)
                    return
            except ValueError:
                pass
        chunks: list[bytes] = []
        total = 0
        disconnect: Message | None = None
        while True:
            message = await receive()
            if message["type"] == "http.disconnect":
                disconnect = cast(Message, message)
                break
            body = message.get("body", b"")
            total += len(body)
            if total > MAX_REQUEST_BODY_BYTES:
                await self._reject(scope, receive, send)
                return
            if body:
                chunks.append(body)
            if not message.get("more_body", False):
                break
        buffered = b"".join(chunks)
        delivered = False

        async def replay() -> Message:
            nonlocal delivered
            if not delivered:
                delivered = True
                if disconnect is not None and not buffered:
                    return disconnect
                return cast(
                    Message,
                    {
                        "type": "http.request",
                        "body": buffered,
                        "more_body": disconnect is not None,
                    },
                )
            if disconnect is not None:
                return disconnect
            return await receive()

        await self.app(scope, replay, send)

    @staticmethod
    async def _reject(scope: Scope, receive: Receive, send: Send) -> None:
        response = JSONResponse({"detail": "request body too large"}, status_code=413)
        await response(scope, receive, send)


@asynccontextmanager
async def lifespan(_: FastAPI) -> AsyncIterator[None]:
    """Migrate + backfill the DB, rehydrate active game sessions, run the
    background feeds + periodic ledger backfill + TTL reaper; clean up on
    shutdown."""

    cancelled: asyncio.CancelledError | None = None

    async def _safe_stop(name: str, awaitable: Awaitable[object]) -> None:
        nonlocal cancelled
        try:
            await awaitable
        except asyncio.CancelledError as exc:
            cancelled = cancelled or exc
            log.warning("shutdown: %s cancelled", name)
        except BaseException:
            log.warning("shutdown: %s failed", name, exc_info=True)

    async def _shutdown_all() -> None:
        nonlocal cancelled
        if warmup is not None:
            warmup.cancel()
            try:
                await warmup
            except asyncio.CancelledError as exc:
                current = asyncio.current_task()
                if current is not None and current.cancelling() > 0:
                    cancelled = cancelled or exc
                    log.warning("shutdown: champion warmup drain cancelled")
                # else: warmup's own expected cancellation
            except BaseException:
                log.warning("shutdown: champion warmup drain failed", exc_info=True)
        await _safe_stop("backfill.stop", backfill.stop())
        await _safe_stop("telemetry.stop", telemetry.stop())
        await _safe_stop("reaper.stop", reaper.stop())
        await _safe_stop("hub.close", hub.close())
        stopped = 0
        try:
            stopped = await engine.shutdown_engines()
        except asyncio.CancelledError as exc:
            cancelled = cancelled or exc
            log.warning("shutdown: engine.shutdown_engines cancelled")
        except BaseException:
            log.warning("shutdown: engine.shutdown_engines failed", exc_info=True)
        if stopped:
            log.info("stopped %d stockfish process(es) on shutdown", stopped)
        try:
            if await engine.shutdown_opponent_executor():
                log.info("drained opponent search executor on shutdown")
        except asyncio.CancelledError as exc:
            cancelled = cancelled or exc
            log.warning("shutdown: opponent executor drain cancelled")
        except BaseException:
            log.warning("shutdown: opponent executor drain failed", exc_info=True)
        try:
            if await analyze.shutdown():
                log.info("stopped analysis stockfish on shutdown")
        except asyncio.CancelledError as exc:
            cancelled = cancelled or exc
            log.warning("shutdown: analyze.shutdown cancelled")
        except BaseException:
            log.warning("shutdown: analyze.shutdown failed", exc_info=True)

    warmup: asyncio.Task[None] | None = None
    try:
        engine.startup()
        analyze.startup()
        await asyncio.to_thread(db.migrate)
        try:
            backfilled = await asyncio.to_thread(db.backfill_arena)
        except Exception:
            # Startup must survive a malformed ledger row/file: log and keep
            # serving with whatever SQLite already holds; periodic backfill
            # retries later.
            log.warning("startup arena backfill failed; continuing", exc_info=True)
            backfilled = 0
        if backfilled:
            log.info("backfilled %d arena ledger row(s) at startup", backfilled)
        # Keep the mirror current while up: the trainer appends ledger rows
        # continuously and a startup-only import left SQLite (and anything reading
        # it) stale until the next restart. Idempotent tick (see server.backfill).
        backfill.start()
        # Restart resilience: rebuild in-progress games from SQLite before serving,
        # so GET/WS/moves on a pre-restart game and the lobby's active list survive
        # deploys. Runs before the reaper starts so restored sessions are visible
        # to its first scan.
        await asyncio.to_thread(engine.rehydrate_active)
        telemetry.start()
        reaper.start()
        warmup = asyncio.create_task(model_server.warmup_async(), name="champion-warmup")
        yield
    finally:
        try:
            try:
                await _shutdown_all()
            finally:
                # model_server.shutdown runs even if a cleanup step was
                # cancelled/raised; the pending cancellation is re-raised only
                # after every step had its chance to run.
                try:
                    model_server.shutdown()
                except BaseException:
                    log.warning(
                        "shutdown: model_server.shutdown failed", exc_info=True
                    )
        finally:
            if cancelled is not None:
                raise cancelled


def _spa_bundle_ready() -> bool:
    """True only when web/dist is the canonical React build.

    A stale bundle from another client also has an index.html; serving it would
    silently ship a different application than the one CI builds. Require the
    React mount element and (when present) a matching build manifest.
    """
    index = config.WEB_DIST / "index.html"
    try:
        html = index.read_text(encoding="utf-8")
    except OSError:
        return False
    if 'id="app"' not in html and "id='app'" not in html:
        return False
    manifest = config.WEB_DIST / "build-manifest.json"
    if manifest.is_file():
        try:
            import json

            data = json.loads(manifest.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            return False
        if data.get("client") != "react":
            return False
    return True


def create_app() -> FastAPI:
    app = FastAPI(title="The Fool's Gambit", version="2.0.0", lifespan=lifespan)
    # Rate limit and body limit sit inside CORS so 429/413 carry CORS headers
    # for the dev origin. The body limit rejects oversized payloads before
    # FastAPI parses JSON on the event loop.
    app.add_middleware(TokenBucketRateLimit)
    app.add_middleware(RequestBodyLimitMiddleware)
    app.add_middleware(
        CORSMiddleware,
        allow_origins=ALLOWED_ORIGINS,
        allow_credentials=True,
        allow_methods=["*"],
        allow_headers=["*"],
    )

    @app.exception_handler(RequestValidationError)
    async def _validation_error_handler(
        request: Request, exc: RequestValidationError
    ) -> JSONResponse:
        """Omit echoed input from /api/analyze validation errors (size safety)."""
        if request.url.path != "/api/analyze":
            return await request_validation_exception_handler(request, exc)
        errors = [
            {key: value for key, value in error.items() if key != "input"}
            for error in exc.errors()
        ]
        return JSONResponse(status_code=422, content={"detail": jsonable_encoder(errors)})

    app.include_router(play.router, prefix="/api")
    app.include_router(games.router, prefix="/api")
    app.include_router(train.router, prefix="/api")
    app.include_router(analyze.router, prefix="/api")
    app.include_router(stockfish_api.router, prefix="/api")
    app.include_router(ws_router)

    @app.get("/api/health/live")
    def health_live() -> dict[str, bool]:
        """Process-only liveness: the event loop is answering."""
        return {"ok": True}

    @app.get("/api/health/ready")
    def health_ready() -> dict[str, object]:
        """Dependency readiness: DB and disk are required; champion is reported."""
        checks = {
            "db": db.ping(),
            "disk_free_gb": round(shutil.disk_usage(config.ROOT).free / (1024**3), 1),
            "champion": model_server.available(),
            "stockfish": stockfish.resolve_binary() is not None,
        }
        ok = bool(checks["db"]) and float(checks["disk_free_gb"]) >= 1.0
        return {"ok": ok, "checks": checks}

    @app.get("/api/health")
    def health() -> dict[str, object]:
        """Composite health: readiness with the same shape as /api/health/ready."""
        return health_ready()

    # FS-9: single-origin serving of the built web client when it exists (CORS
    # above stays for the Vite dev server). Mounted last so /api + /ws win.
    # Only the canonical React artifact is served; a stale Svelte/other bundle
    # must not silently become the production UI.
    if (
        config.WEB_DIST.is_dir()
        and (config.WEB_DIST / "assets").is_dir()
        and _spa_bundle_ready()
    ):
        app.mount("/assets", StaticFiles(directory=str(config.WEB_DIST / "assets")), name="assets")

        @app.get("/{full_path:path}", include_in_schema=False)
        async def spa_fallback(full_path: str) -> FileResponse:
            """Serve real files (favicon etc.); everything else is the SPA's index.html
            so client-side routes like /play, /watch resolve on hard navigation.
            Unknown API/WS paths 404 instead of masquerading as the SPA."""
            if full_path == "api" or full_path.startswith(("api/", "ws", "ws/")):
                raise HTTPException(status_code=404, detail="Not Found")
            candidate = (config.WEB_DIST / full_path).resolve()
            if full_path and candidate.is_file() and candidate.is_relative_to(config.WEB_DIST.resolve()):
                return FileResponse(candidate)
            return FileResponse(config.WEB_DIST / "index.html")

        log.info("serving React web client from %s", config.WEB_DIST)
    else:
        log.warning(
            "web client not mounted: expected a React build with id=\"app\" in %s",
            config.WEB_DIST,
        )

    return app


app = create_app()
