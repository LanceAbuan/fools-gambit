# Fool's Gambit

> An AlphaZero-inspired chess AI that learns through self-play, with a live
> training dashboard and a playable web client.

[![Python](https://img.shields.io/badge/Python-3.13-3fb950?logo=python)](https://python.org)
[![FastAPI](https://img.shields.io/badge/FastAPI-0.115+-009688?logo=fastapi)](https://fastapi.tiangolo.com)
[![React](https://img.shields.io/badge/React-19-149eca?logo=react)](https://react.dev)
[![PyTorch](https://img.shields.io/badge/PyTorch-2.15-ee4c2c?logo=pytorch)](https://pytorch.org)
[![License](https://img.shields.io/badge/license-MIT-8b949e)](#license)

## What it does

Fool's Gambit trains a chess network from self-play games. A Rust/PyO3 core
provides fast move generation, encoding, MCTS, and ONNX Runtime inference.
A FastAPI backend serves the game API, archive, analysis, metrics, and
WebSocket streams. The canonical React client lets you play against the
current champion or watch training activity.

The project is local-first: the same machine can run the trainer, worker
fleet, and web server. A tunnel is optional and should only be enabled after
the security and admission-control work is complete.

## Architecture

```text
Browser (React 19)
    |
    | HTTP + WebSocket
    v
FastAPI (server/)
    |-- play / archive / analysis APIs
    |-- SQLite (games, moves, arena ledger)
    |-- WebSocket hub (lobby, game:{id}, train)
    |-- champion loader (runs/<regime>/champion.json)
    |
    +--> training pipeline (training/)
            |-- self-play / MCTS
            |-- PyTorch trainer
            |-- arena + promotion
            |-- Rust worker spool
            +-- ONNX export
                    |
                    v
              gambit_core (Rust/PyO3)
              movegen · encoder · MCTS · ORT
```

## Repository layout

| Path | Purpose |
|------|---------|
| `server/` | FastAPI app, WebSocket hub, SQLite, game sessions, analysis |
| `training/` | Encoder, model, MCTS, self-play, trainer, ladder, resume |
| `gambit_core/` | Rust/PyO3 movegen, encoder, MCTS, self-play, ORT bindings |
| `web/` | Canonical React + TypeScript client |
| `scripts/` | Train, serve, benchmark, export, launcher, and ops entry points |
| `tests/` | Python and cross-language regression tests |
| `docs/` | Architecture, research, audits, and execution plans |
| `models/` | Generated ONNX artifacts |
| `runs/` | Run state, checkpoints, spool, and champion pointers |

## Prerequisites

- Python 3.13 (the project pins `>=3.13,<3.14`)
- [uv](https://docs.astral.sh/uv/) for Python dependency management
- Node.js 22.12+ for the React client
- Rust stable toolchain for `gambit_core`
- Stockfish, optional, for engine opponents and analysis
- NVIDIA GPU + CUDA, optional but recommended for training/inference

## Installation

```bash
git clone https://github.com/LanceAbuan/fools-gambit
cd fools-gambit

# Python environment (uses pyproject.toml + uv.lock)
uv sync --frozen

# Build the Rust extension into the uv environment (with ONNX Runtime support)
uv run --with maturin maturin develop --release -m gambit_core/Cargo.toml --features onnx

# Canonical web client
cd web
npm ci
npm run build
cd ..
```

`requirements.txt` is intentionally retired; it only points back to the
supported `uv` path.

## Running locally

```bash
# API with reload on http://127.0.0.1:8000
uv run python scripts/serve.py --reload

# In a second terminal: React/Vite dev server on http://127.0.0.1:5173
cd web
npm run dev
```

For a single-origin production-style run, build the client first
(`npm --prefix web run build`), then:

```bash
# API + built React client on http://127.0.0.1:8000
uv run python scripts/serve.py
```

On Windows, `scripts\launch_web.cmd` provides the same single-origin launcher.
It binds `127.0.0.1` unless `--lan` is passed explicitly. `scripts\launch_trainer.cmd`
launches the current `night-v2` Python self-play run through `scripts\launch_night.py`
(override the run id with `FSG_RUN_ID`). The optional fleet and feeder launchers use
the same `FSG_RUN_ID`; they create `data/` and `runs/`, check their required paths,
and write logs under `data/`.

```bash
# Training (example profile; see scripts/train.py --help)
uv run python scripts/train.py --profile night-v2 --regime scratch --run-id my-run
```

## Configuration

The process environment is authoritative; `.env` is not auto-loaded.
See `.env.example` for the full reference.

#### FastAPI / web server

| Variable | Default | Purpose |
|----------|---------|---------|
| `FSG_DB` | `data/gambit.db` | SQLite archive path |
| `FSG_ADMIN_TOKEN` | empty | Admin token; empty disables protected control routes (503) |
| `FSG_ORIGINS` | `http://localhost:5173,http://127.0.0.1:5173` | Comma-separated CORS origins |
| `FSG_METRICS` | `data/metrics.json` | Trainer metrics snapshot |
| `FSG_CHECKPOINTS` | `data/checkpoints` | Legacy checkpoint directory (serving/listings use the registry) |
| `FSG_RUNS` | `runs` | Run-lineage root and legacy champion-pointer fallback |
| `FSG_ARTIFACTS` | `artifacts` | Content-addressed model artifact store root |
| `FSG_ARTIFACT_CHANNEL` | `champion` | Published model channel served to new games |
| `FSG_ONNX_MODELS` | unset | Optional worker ONNX export directory (`latest.json`) |
| `FSG_TRAIN_LOG` | `data/train_log.jsonl` | Training journal |
| `FSG_ARENA_LEDGER` | `data/arena.jsonl` | Arena result ledger |
| `FSG_WEB_DIST` | `web/dist` | Built React client directory |
| `FSG_GAME_TTL_MIN` | `30` | Idle-game timeout in minutes |
| `FSG_RATE_CAPACITY` | `20` | Per-IP POST burst capacity |
| `FSG_RATE_REFILL` | `2.0` | Per-IP POST refill per second |
| `FSG_STOCKFISH` | auto-detect | Web Stockfish binary; then `tools/`, then `PATH` |

#### Training / Stockfish / Hugging Face

| Variable | Default | Purpose |
|----------|---------|---------|
| `STOCKFISH_PATH` | auto-detect | Training/CLI Stockfish binary; then `tools/`, then `PATH` |
| `HF_TOKEN` | empty | Hugging Face token; empty skips checkpoint uploads |
| `HF_REPO` | `LanceAbuan/chess-alpha-zero` | Legacy `training.trainer` repo; v2 uses per-regime repos |
| `MODEL_DIR` | `/tmp/chess-models` | Legacy `training.trainer` checkpoint directory |
| `CUDA_VISIBLE_DEVICES` | all visible | GPU selection for PyTorch/training |

#### Rust fast path / ONNX Runtime

| Variable | Default | Purpose |
|----------|---------|---------|
| `GAMBIT_CORE_FASTPATH` | off | `1`/`true`/`yes`/`on` enables the Rust hot path; read at import |
| `GAMBIT_ORT_CUDA` | `1` | `0` forces CPU; any other value tries CUDA first |
| `GAMBIT_ORT_INTRA_THREADS` | `1` | ONNX Runtime compute threads per worker session |
| `ORT_DYLIB_PATH` | auto-detect | ONNX Runtime DLL; `launch_fleet.cmd` defaults to the uv venv copy |

#### React / Vite

| Variable | Default | Purpose |
|----------|---------|---------|
| `VITE_API_URL` | empty | Build-time API base override; default is same-origin (Vite dev proxies `/api` and `/ws` to `127.0.0.1:8000`) |

## Validation

CI runs these checks on every pull request (Python lint/tests, Rust
tests/clippy, React typecheck/unit/build, Playwright e2e with Chromium, and
Windows PowerShell/launcher checks). Locally:

```bash
# Python lint + tests
uv run ruff check .
uv run pytest -q

# Rust (CI-equivalent: build/test the onnx feature against an ORT dylib)
# Linux/macOS setup; Windows PowerShell uses $env:ORT_DYLIB_PATH instead:
#   $env:ORT_DYLIB_PATH = ".venv\Lib\site-packages\onnxruntime\capi\onnxruntime.dll"
pip install onnxruntime
export ORT_DYLIB_PATH="$(python -c "import onnxruntime, pathlib; capi=pathlib.Path(onnxruntime.__file__).resolve().parent/'capi'; patterns=('onnxruntime.dll','libonnxruntime.dylib','libonnxruntime.so*'); print(next(p for p in (hit for pattern in patterns for hit in sorted(capi.glob(pattern))) if p.is_file()))")"
cargo test --manifest-path gambit_core/Cargo.toml --features onnx
cargo clippy --manifest-path gambit_core/Cargo.toml --features onnx --all-targets -- -D warnings
# The default (no-feature) cargo test remains hermetic; the onnx feature and
# ORT_DYLIB_PATH are what CI's Rust job uses to exercise ORT/selfplay parity.

# Rust extension + ORT-gated Python tests (same gate as CI's python job)
uv run --with maturin maturin develop --release -m gambit_core/Cargo.toml --features onnx
FSG_REQUIRE_ORT=1 uv run pytest -q tests/test_gambit_core_selfplay.py tests/test_rust_workers.py

# React
cd web
npm run typecheck
npm test
npm run build
npx playwright install chromium
npm run test:e2e
```

## Current improvement program

The active plans are:

- [Training engine redesign](docs/plans/2026-12-06-training-engine-redesign.md)
- [High-level execution plan](docs/plans/2026-12-04-high-level.md)
- [Technical implementation plan](docs/plans/2026-12-04-technical.md)

The order is training correctness, durability, measurement integrity,
security/resource bounds, backend/Rust/frontend contracts, reproducible
delivery, and finally measurement-gated optimization.

## License

MIT. See [LICENSE](LICENSE).
