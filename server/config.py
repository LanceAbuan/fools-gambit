"""Runtime configuration, read from the environment at import time."""
from __future__ import annotations

import os
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent

DB_PATH: Path = Path(os.environ.get("FSG_DB", str(ROOT / "data" / "gambit.db")))
ADMIN_TOKEN: str = os.environ.get("FSG_ADMIN_TOKEN", "")
ALLOWED_ORIGINS: list[str] = [
    origin.strip()
    for origin in os.environ.get(
        "FSG_ORIGINS",
        "http://localhost:5173,http://127.0.0.1:5173",
    ).split(",")
    if origin.strip()
]
METRICS_PATH: Path = Path(os.environ.get("FSG_METRICS", str(ROOT / "data" / "metrics.json")))
CHECKPOINTS_DIR: Path = Path(os.environ.get("FSG_CHECKPOINTS", str(ROOT / "data" / "checkpoints")))
RUNS_DIR: Path = Path(os.environ.get("FSG_RUNS", str(ROOT / "runs")))
# Published model artifacts (manifest-first serving). The directory is the
# ArtifactStore root: <ARTIFACTS_DIR>/artifacts/<id>/manifest.json plus
# <ARTIFACTS_DIR>/channels/<channel>. The resolver also accepts the plan's
# <ARTIFACTS_DIR>/models/<id> layout for migration.
ARTIFACTS_DIR: Path = Path(os.environ.get("FSG_ARTIFACTS", str(ROOT / "artifacts")))
ARTIFACT_CHANNEL: str = os.environ.get("FSG_ARTIFACT_CHANNEL", "champion")
# Worker ONNX export channel (latest.json). Run-scoped inside the trainer, so
# the server only looks when explicitly told where it is (plan §9: the server
# does not guess trainer paths).
ONNX_MODELS_DIR: Path | None = (
    Path(os.environ["FSG_ONNX_MODELS"]) if os.environ.get("FSG_ONNX_MODELS") else None
)
TRAIN_LOG_PATH: Path = Path(os.environ.get("FSG_TRAIN_LOG", str(ROOT / "data" / "train_log.jsonl")))
ARENA_LEDGER_PATH: Path = Path(os.environ.get("FSG_ARENA_LEDGER", str(ROOT / "data" / "arena.jsonl")))
# Stockfish Elo benchmark feed inputs written by scripts/bench_sf.py
# (server/stockfish_elo.py serves GET /api/stockfish/elo from these files).
SF_BENCH_PATH: Path = Path(
    os.environ.get("FSG_SF_BENCH", str(ROOT / "data" / "sf_bench.jsonl"))
)
SF_CALIBRATION_PATH: Path = Path(
    os.environ.get("FSG_SF_CALIBRATION", str(ROOT / "data" / "sf_calibration.json"))
)
WEB_DIST: Path = Path(os.environ.get("FSG_WEB_DIST", str(ROOT / "web" / "dist")))
GAME_TTL_MIN: float = float(os.environ.get("FSG_GAME_TTL_MIN", "30"))
RATE_LIMIT_CAPACITY: int = int(os.environ.get("FSG_RATE_CAPACITY", "20"))
RATE_LIMIT_REFILL: float = float(os.environ.get("FSG_RATE_REFILL", "2.0"))
# Secure-cookie policy for per-game capability cookies:
#   auto   -> Secure on HTTPS (including trusted-proxy X-Forwarded-Proto)
#   always -> Secure unconditionally (production behind a TLS terminator)
#   never  -> never Secure (isolated local development only)
COOKIE_SECURE: str = os.environ.get("FSG_COOKIE_SECURE", "auto").strip().lower()
# Per-client live-game admission. The global cap protects the box; this one
# stops a single client from consuming every slot.
MAX_ACTIVE_GAMES_PER_IP: int = int(os.environ.get("FSG_MAX_ACTIVE_GAMES_PER_IP", "8"))
# WebSocket admission bounds (SRV-008). Loopback/dev defaults are generous;
# public deployments should tune them to the box's capacity.
WS_MAX_CONNECTIONS: int = int(os.environ.get("FSG_WS_MAX_CONNECTIONS", "200"))
WS_MAX_CONNECTIONS_PER_IP: int = int(os.environ.get("FSG_WS_MAX_CONNECTIONS_PER_IP", "20"))
WS_MAX_TOPICS_PER_SOCKET: int = int(os.environ.get("FSG_WS_MAX_TOPICS", "8"))
WS_MAX_FRAME_BYTES: int = int(os.environ.get("FSG_WS_MAX_FRAME_BYTES", "65536"))
# Inbound control-frame budget per socket (token window). The UI sends only a
# handful of subscribe/unsubscribe frames per page view, so a generous cap
# stops a client from spinning the server on malformed/repeated frames without
# affecting normal reconnects.
WS_MAX_INBOUND_FRAMES: int = int(os.environ.get("FSG_WS_MAX_INBOUND_FRAMES", "60"))
WS_INBOUND_WINDOW_SECONDS: float = float(
    os.environ.get("FSG_WS_INBOUND_WINDOW_SECONDS", "10")
)
# Only peers in this list may supply client identity via CF-Connecting-IP /
# X-Forwarded-For. The default covers a local cloudflared tunnel (loopback);
# direct public clients can never spoof another visitor's per-IP bucket.
TRUSTED_PROXIES: list[str] = [
    proxy.strip()
    for proxy in os.environ.get("FSG_TRUSTED_PROXIES", "127.0.0.1,::1").split(",")
    if proxy.strip()
]
