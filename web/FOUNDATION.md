# web foundation

React + Vite + TypeScript production client for The Fool's Gambit: Home, Play,
Watch, Training, Archive, and About routes backed by the FastAPI REST/WebSocket
API (with mocked Playwright coverage and an opt-in real-backend smoke).

## Commands

| Command | Purpose |
| --- | --- |
| `npm run dev` | Vite dev server on `127.0.0.1:5173` (proxies `/api`, `/ws` to `127.0.0.1:8000`) |
| `npm run build` | Typecheck + production build; `postbuild` writes `dist/build-manifest.json` with `client: "react"` |
| `npm run typecheck` | `tsc --noEmit` |
| `npm test` | Vitest unit tests (jsdom) |
| `npm run test:e2e` | Playwright browser suite (mocked API/WS; opt-in real-backend spec) |

## Layout

```
src/
  app/
    layout/AppShell.tsx      # header, nav, footer, page transitions
    routes/*Page.tsx         # lazy route modules
    providers.tsx            # theme sync, Motion, Tooltip, Toast
    ErrorBoundary.tsx        # root error boundary
    router.tsx               # route table; all pages lazy-loaded
  components/
    ui/                      # Button, Dialog, Tabs, Select, Toast, ...
    PagePlaceholder.tsx      # shared handoff card
  lib/
    api/                     # config, Zod schemas, typed REST client, errors
    ws/                      # state machine, registry, socket, heartbeat
    live/                    # run-scoped live/game_end reducer
    stores/                  # Zustand stores + socket bindings
    theme.ts                 # theme preference/localStorage helpers
  styles/                    # tokens, global, 12-col grid, motion, pages
  test/                      # Vitest setup + FakeWebSocket
```

## Route files

| Route | File | Handoff |
| --- | --- | --- |
| `/` | `src/app/routes/HomePage.tsx` | Landing/navigation |
| `/play` | `src/app/routes/PlayPage.tsx` | Board, move list, game controls |
| `/watch` | `src/app/routes/WatchPage.tsx` | Lobby, live boards, journal |
| `/training` | `src/app/routes/TrainingPage.tsx` | Metrics, Elo, checkpoints |
| `/archive` | `src/app/routes/ArchivePage.tsx` | Archive list + PGN export |
| `/about` | `src/app/routes/AboutPage.tsx` | Static project notes |
| `*` | `src/app/routes/NotFoundPage.tsx` | 404 |

Each placeholder contains a `TODO(feature: …)` describing the intended store/API
usage. Replace the page contents; keep the route path and lazy-loading shape.

## Store APIs

All stores are vanilla Zustand stores with a bound React hook. Import the hook
in components and the `.store` for tests or non-React code.

- `useSettingsStore` / `settingsStore` — `theme: 'light'|'dark'|'system'`,
  `resolvedTheme`, `setTheme()`, `cycleTheme()`, `syncSystemTheme()`. Persists
  only the theme preference under `fsg.theme`.
- `useSessionStore` / `sessionStore` — `gameId`, `playToken`, `orientation`,
  `opponent`, `strength`, `socketState`; `setSession()`, `setPlayToken()`,
  `setSocketState()`, `clearSession()`. **Play tokens are memory-only**.
- `usePlayStore` / `playStore` (factory `createPlayStore(client?)`) — `game`,
  `gameId`, `status`, `error`; `newGame()`, `loadGame()`, `move()`, `undo()`,
  `resign()`, `applyRemoteState()`, `applyPosition()`, `reset()`.
- `useWatchStore` / `watchStore` (factory `createWatchStore()`) — `connection`,
  `lobby`, `live` (run-scoped slots), `logs`, `metrics`; `ingest(message)`,
  `setConnection()`, `clear()`.
- `useMetricsStore` / `metricsStore` (factory `createMetricsStore(client?)`) —
  `snapshot`, `status`, `error`, `lastUpdatedAt`; `refresh()`, `ingest()`,
  `reset()`.
- `bindSocketToStores(socket?)` wires status + messages into the stores and
  returns an idempotent teardown. `AppProviders` installs it and starts the
  shared socket automatically; feature code only needs topic subscriptions.
  `watchGameTopic(gameId, token?)` subscribes the shared socket to a game topic
  and returns an unsubscribe function.

## API and WebSocket

- REST: `api` (or `createApiClient({ baseUrl, fetchImpl })`) from
  `src/lib/api`. Methods: `health`, `newGame`, `getGameState`, `move`, `undo`,
  `resign`, `getGames`, `getGamePgn`, `getMetrics`, `getCheckpoints`,
  `rotatePlayToken`. Responses are parsed with Zod; failures throw `ApiError`,
  `NetworkError`, `TimeoutError`, or `ResponseValidationError`.
- Base resolution: explicit `VITE_API_URL` → same-origin. In dev Vite proxies
  `/api` and `/ws` to `127.0.0.1:8000`; production is served by FastAPI on the
  same origin. All requests use `credentials: 'include'`.
- Token support: pass `token` to any method that needs `X-Play-Token`. Tokens
  are never written to storage or included in errors/logs.
- WS: `socket` (or `new GambitSocket(url, options)`) from `src/lib/ws`.
  Explicit states: `idle → connecting → open`, `open/connecting → backoff →
  connecting`, `stop → idle`, `destroy → disposed`. Subscribe with
  `socket.subscribe('game:ID', { token })`. The registry tracks `last_seq`
  per topic and resubscribes on reconnect; `getTopics()` redacts tokens.
- The server currently ignores `last_seq` (snapshot/backlog resync), but the
  client tracks it so the contract can be honored without API changes.

## Design tokens

`src/styles/tokens.css` defines semantic variables for both themes. Toggle by
setting `document.documentElement.dataset.theme` to `light` or `dark`; the
inline script in `index.html` applies the stored/system theme before paint.

- Light: paper `#f7f7f4`, ink `#111111`, cobalt `#1d4ed8`, hairline `#dcdcd6`.
- Dark: obsidian `#0b0d0f`, surface `#12151a`, text `#f3f4f6`, muted
  `#8b939e`, cobalt `#6ea8fe`, hairline `#262a31`, lime `#c7f36b` **only**
  for live/positive status.
- Type: Inter + IBM Plex Mono; labels use mono uppercase with tracking.
- Geometry: 2px corners, 1px hairlines, strict 12-column `.grid-12` with
  `.span-*` / `.span-md-*` / `.span-lg-*` / `.span-xl-*` helpers.
- Motion: `--duration-*` / `--ease-*`; `MotionConfig reducedMotion="user"`
  and CSS `prefers-reduced-motion` are already wired.
- UI primitives live in `src/components/ui` and are exported from its
  `index.ts`. Use `StatusPill tone="live"|"positive"` for lime status; do not
  use lime decoratively.

## Tests

Vitest covers schema parsing, API base resolution, token headers/no
persistence, socket lifecycle, reconnect/backoff, stale heartbeat, journal
identity, and run-scoped event reduction. Playwright covers shell/navigation,
Play live/offline/demo, Watch/Training/Archive flows, mobile layout, and
keyboard/a11y checks; `tests/e2e/real-backend.spec.ts` is opt-in for a live
backend.

## Assumptions

- Backend contract follows `docs/UPGRADE_PLAN.md` §14.0 and the current
  `server/` implementation (including additive metrics keys and `run_id` on
  live/game_end frames).
- The server is the source of truth for game state; the client never logs or
  persists play tokens.
- The `train` topic is the only heartbeat (metrics every 10s); other topics
  rely on socket close/reconnect rather than synthetic heartbeats.
- No Tailwind, no prebuilt theme, no gradients, no screenshots/browser tooling
  were used to produce this foundation.
- `scripts/write-build-manifest.mjs` writes `client: "react"`. The server on
  this branch now accepts the React manifest and rejects stale Svelte
  artifacts; set `FSG_WEB_DIST` to this package's `dist/` for a local demo
  before the final directory cutover.