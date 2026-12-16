"""Boot the API server: `uv run python scripts/serve.py [--reload] [--port 8000]`."""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

# `python scripts/serve.py` puts scripts/ on sys.path, not the repo root — fix it
# so `server` (and its package-relative imports) resolve.
ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import uvicorn

from server import config


def main() -> None:
    parser = argparse.ArgumentParser(description="Run The Fool's Gambit API")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8000)
    parser.add_argument("--reload", action="store_true")
    args = parser.parse_args()
    uvicorn.run(
        "server.main:app",
        host=args.host,
        port=args.port,
        reload=args.reload,
        ws_max_size=config.WS_MAX_FRAME_BYTES,
        # The app resolves client IPs and the HTTPS scheme itself from explicit
        # trusted proxies (clientip.resolve_client_ip/resolve_scheme); uvicorn's
        # default loopback proxy-header rewrite would bypass that policy.
        proxy_headers=False,
    )


if __name__ == "__main__":
    main()
