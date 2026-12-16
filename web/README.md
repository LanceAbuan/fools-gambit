# Fool's Gambit web client

React + Vite + TypeScript replacement for the original Svelte and legacy React
clients. Swiss-first design with two first-class themes:

- **Light:** paper white, ink, cobalt, strict grid.
- **Dark:** Obsidian surfaces with the same Swiss layout and cobalt; lime is
  reserved for live/positive status.

## Commands

```sh
npm ci
npm run dev        # Vite on 127.0.0.1:5173, proxying /api and /ws
npm run typecheck  # tsc --noEmit
npm test           # Vitest
npm run build      # typecheck + production build + React manifest
npx playwright install chromium
npm run test:e2e   # Playwright browser suite (mocked API/WS)
```

An opt-in real-backend smoke (`tests/e2e/real-backend.spec.ts`) runs when a live
FastAPI server is on `:8000` and `FSG_E2E_REAL_BACKEND=1` is set:

```sh
FSG_E2E_REAL_BACKEND=1 npx playwright test tests/e2e/real-backend.spec.ts
```

Node 22.12+ is required. The repository has an `.nvmrc`; CI uses Node 22.

## Backend

The client uses the FastAPI REST API and `/ws` WebSocket endpoint. By default
the client is same-origin: in dev, Vite proxies `/api` and `/ws` to
`127.0.0.1:8000`; set `VITE_API_URL` only to point the client at a different
backend origin explicitly.

For a real-data local run from the repository root, point the backend at the
canonical checkout's data without copying it:

```powershell
$env:FSG_DB = 'D:\github repos\fools-gambit-auto\data\gambit.db'
$env:FSG_METRICS = 'D:\github repos\fools-gambit-auto\data\metrics.json'
$env:FSG_TRAIN_LOG = 'D:\github repos\fools-gambit-auto\data\train_log.jsonl'
$env:FSG_ARENA_LEDGER = 'D:\github repos\fools-gambit-auto\data\arena.jsonl'
$env:FSG_RUNS = 'D:\github repos\fools-gambit-auto\runs'
$env:FSG_ARTIFACTS = 'D:\github repos\fools-gambit-auto\artifacts'
$env:FSG_WEB_DIST = "$PWD\web\dist"
```

Then run the FastAPI server from the repository root and open its origin. The
client never fabricates metrics: when the backend or a data source is
unavailable, it renders an explicit offline/empty state.

## Structure

- `src/app/` — shell, router, providers, lazy routes.
- `src/components/ui/` — custom Radix-backed primitives.
- `src/features/` — Play, Watch, Training, Archive, Home, About.
- `src/lib/api/` — typed REST client, Zod schemas, safe errors.
- `src/lib/ws/` — connection state machine, subscriptions, heartbeat.
- `src/lib/stores/` — Zustand stores and socket bindings.
- `src/styles/` — Swiss tokens, themes, grid, motion, global styles.

## Security and data rules

- Play tokens stay in memory; never persist or log them.
- The server is authoritative for live game state.
- Live/game-end events are scoped by `run_id`.
- Journal and live collections are bounded.
- No imports from the deleted legacy Svelte/React clients.