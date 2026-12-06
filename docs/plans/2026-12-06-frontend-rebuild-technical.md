# Fool's Gambit — Frontend Rebuild Technical Plan

Date: 2026-12-06
Status: proposed
Companion: [High-level execution plan](2026-12-06-frontend-rebuild-high-level.md)
Source baseline: `19ba11a` (green `main` after PR #259)
Execution constraint: static review/editing unless a runtime window is scheduled
Runtime gate: CI, Playwright artifacts, or an explicitly approved browser session

## How to use this document

Task IDs are stable and should appear in branch names, commits, and PR titles.
Priorities are P0 (cutover blocker), P1 (required for parity), P2 (polish), and
P3 (post-rebuild option). File ownership is the default; cross-owner edits need
an integration note in the PR.

"Tests to add" describes required coverage, not tests already executed. No
runtime verification is claimed by this plan. The old clients are reference
material only through git history; `web-next/` must not import them.

## Global invariants

- `web-next/` never imports from `web/` or `web-react/`.
- The final tree has exactly one frontend directory: `web/`.
- The server is authoritative for live game state and terminal status.
- A bare FEN never overrides a server-provided `status`, `winner`, or `reason`.
- Capability tokens stay in memory; they are never written to local storage,
  session storage, logs, analytics, or error messages.
- Every WebSocket subscription is registered once and restored after reconnect.
- A socket from an old connection cannot mutate state after teardown.
- Live games and `game_end` events are scoped by trainer run.
- Replayed journal entries are deduplicated by stable content, not arrival time.
- Every collection rendered from a stream has a hard bound.
- Every async surface has loading, empty, error, and success states.
- Every interactive primitive is keyboard and touch accessible.
- No old theme name, asset, or compatibility shim survives cutover.
- No runtime claim is made without CI output or a recorded browser session.

## 1. Target architecture

### 1.1 Workspace layout

```text
web-next/
  index.html
  package.json
  vite.config.ts
  tsconfig.json
  scripts/
    write-build-manifest.mjs
    check-no-legacy-imports.mjs
  src/
    main.tsx
    app/
      App.tsx
      router.ts
      routes.ts
      providers.ts
      errors.ts
    design/
      tokens.css
      themes.css
      typography.css
      motion.css
      global.css
    components/
      ui/
      board/
      charts/
      feedback/
    features/
      home/
      play/
      watch/
      about/
    lib/
      api/
        client.ts
        errors.ts
        rest.ts
        socket.ts
        subscriptions.ts
      schemas/
        common.ts
        play.ts
        watch.ts
        metrics.ts
      state/
        session.ts
        settings.ts
        play.ts
        watch.ts
        metrics.ts
      chess/
        demo.ts
        notation.ts
        orientation.ts
      utils/
        time.ts
        format.ts
        storage.ts
        logger.ts
        motion.ts
    routes/
      HomeRoute.tsx
      PlayRoute.tsx
      WatchRoute.tsx
      AboutRoute.tsx
  tests/
    api/
    state/
    schemas/
    chess/
  e2e/
    fixtures/
    play.spec.ts
    watch.spec.ts
    shell.spec.ts
    accessibility.spec.ts
```

### 1.2 Dependency rules

- `app` may import features, components, and lib.
- Features may import components and lib, but not other features' internals.
- Components may import design and lib utilities, but not feature stores.
- `lib/api` and `lib/schemas` are framework-light and testable without React.
- `lib/state` owns external stores and imports API/schemas.
- `design` contains no feature-specific selectors.
- Radix primitives are wrapped by `components/ui`; features do not import Radix
  directly.
- Motion variants and transitions are centralized; features do not invent
  one-off animation curves.
- `chess` contains no network code.
- Tests may import public module entry points, not private implementation details.

### 1.3 Runtime boundaries

- REST calls use `credentials: "include"` and the supported token header.
- WebSocket connections use the same origin in production and the configured
  development backend in Vite dev mode.
- Server payloads are parsed before entering stores.
- UI components receive view models, not raw server payloads.
- Route teardown disposes subscriptions, timers, and listeners.

## 2. Contract inventory

### 2.1 REST contract

| Operation | Method and path | Client responsibility |
|---|---|---|
| Health | `GET /api/health` | Distinguish reachable server from healthy dependencies |
| Liveness | `GET /api/health/live` | Optional lightweight connectivity probe |
| Readiness | `GET /api/health/ready` | Show degraded state without inventing details |
| New game | `POST /api/play/new` | Send color, opponent, strength; retain returned token |
| Game state | `GET /api/play/{id}` | Send capability; treat snapshot as authoritative |
| Move | `POST /api/play/{id}/move` | Send from, to, optional promotion, capability |
| Undo | `POST /api/play/{id}/undo` | Serialize with other mutations |
| Resign | `POST /api/play/{id}/resign` | Serialize with other mutations |
| Archive | `GET /api/games` | Normalize `id`/`game_id` aliases defensively |
| PGN | `GET /api/games/{id}/pgn` | Send capability; return text, not JSON |
| Metrics | `GET /api/metrics` | Parse optional/additive fields defensively |
| Checkpoints | `GET /api/checkpoints` | Render list without assuming a champion |
| Analysis | `POST /api/analyze` | Out of parity scope; reserve a typed extension point |

Error mapping:

- `401`/`403`: capability missing, expired, or invalid; offer recovery/new game.
- `404`: game or resource no longer exists; clear stale route state.
- `409`: mutation conflicts with current game state; refresh snapshot.
- `422`: invalid move or payload; show the server detail without retrying.
- `429`: rate limited; back off and preserve user input.
- Network failure: mark transport unavailable; do not fabricate server state.
- Non-JSON error: preserve status and a safe fallback message.

### 2.2 WebSocket contract

Endpoint: `/ws`.

Client-to-server messages:

```ts
type Subscribe = {
  seq: number;
  type: "subscribe";
  topic: "lobby" | "train" | `game:${string}`;
  last_seq: number;
  token?: string;
};

type Unsubscribe = {
  seq: number;
  type: "unsubscribe";
  topic: "lobby" | "train" | `game:${string}`;
};
```

Server-to-client envelope:

```ts
type ServerMessage = {
  seq: number;
  topic: string;
  type: "position" | "state" | "metrics" | "log" | "live" | "game_end" | "lobby" | "error";
  payload: Record<string, unknown>;
  ts: string;
};
```

Topic responsibilities:

| Topic | Snapshot | Live events | Required behavior |
|---|---|---|---|
| `lobby` | `lobby` with active games | Lobby updates | Replace snapshot, then reduce valid updates |
| `train` | `metrics` plus journal backlog | `metrics`, `log`, `live`, `game_end` | Deduplicate backlog, scope live rows by run |
| `game:{id}` | `state` snapshot | `state`/`position` updates | Require capability; replace snapshot atomically |

Connection rules:

- States: `idle`, `connecting`, `open`, `closed`, `disposed`.
- Reconnect uses capped exponential backoff.
- `open` resubscribes every registered topic exactly once.
- `last_seq` is advisory; snapshots and backlog are the recovery source.
- Heartbeat silence is judged only while the socket is open and the tab visible.
- Visibility regain may force a reconnect when the train topic is stale.
- `stop` and `destroy` clear timers, listeners, handlers, and socket references.
- A stale socket's callbacks are ignored after replacement.

### 2.3 Static artifact contract

- Build directory: `web/dist`.
- Required: `index.html`, `assets/`, and the build manifest.
- `index.html` must contain the expected application mount element (`id="app"`).
- React mounts into that element; the legacy React app's `id="root"` convention
  is not reused.
- The server must continue to reject a stale or non-canonical bundle.
- Rename Svelte-specific server helper/test language to framework-neutral SPA
  terminology during cutover.
- The new build must not depend on files outside `web/dist` at runtime.
- Hashed assets should be cacheable; `index.html` should remain revalidatable.

## 3. Design system specification

### 3.1 Tokens

Define tokens for:

- Color: canvas, surface, elevated surface, text, muted text, border, accent,
  accent contrast, success, warning, danger, focus, board light/dark, and
  coordinates.
- Typography: display, body, mono, size scale, line height, weight, and measure.
- Space: a consistent 4 px base scale with named steps.
- Shape: radius and border widths.
- Elevation: a small set of shadows, not per-component inventions.
- Motion: durations and easing for hover, panel, piece movement, and route
  transitions.
- Breakpoints: 320, 375, 540, 768, 1024, 1280, 1440, and 1920 px.

### 3.2 Themes

- Light and dark themes are first-class, not inverted afterthoughts.
- Theme preference persists in local storage under a new key.
- System preference is the default when no explicit choice exists.
- Theme changes do not remount the app or reset game state.
- Board colors maintain piece and target contrast in both themes.

### 3.3 Primitive behavior

- Buttons: default, hover, active, disabled, loading, focus-visible.
- Dialogs: focus trap, Escape behavior, labelled title, focus restoration.
- Toasts: bounded queue, polite announcement, no essential-only information.
- Tooltips: keyboard reachable and never the sole label for an icon button.
- Fields: label, description, error, disabled, and invalid states.
- Skeletons: stable dimensions to avoid layout shift.
- Empty states: explain what is absent and the next useful action.

### 3.4 Accessibility baseline

- WCAG AA contrast for text and essential controls.
- Minimum 44 by 44 px touch targets for primary mobile controls.
- Visible focus indicator on every interactive element.
- No information conveyed by color alone.
- Reduced-motion mode removes nonessential animation and piece glide.
- Board exposes a text/grid alternative and keyboard move controls.
- Route changes announce the new page title.

### 3.5 Visual direction and motion

The selected direction is a sleek, modern chess club: premium typography,
confident negative space, high-contrast surfaces, one disciplined accent, and a
board that feels like the centerpiece rather than a widget.

Required design artifacts:

- Two or three high-fidelity desktop and mobile concepts.
- A type specimen, color/material sheet, and board treatment.
- A primitive gallery showing every interaction state.
- A short motion study for route, dialog, toast, and piece movement.
- Light and dark versions of the same composition.

Motion rules:

- Use Motion with shared variants from `lib/utils/motion.ts`.
- Animate route transitions, panels, dialogs, toasts, and piece movement.
- Keep interaction response immediate; animation must be interruptible.
- Prefer transform and opacity; avoid layout-thrashing properties.
- Use subtle depth and shadow rather than excessive blur or glass effects.
- Honor reduced motion without removing state feedback.

Anti-goals:

- No generic admin dashboard, template hero, or component-library demo look.
- No default Radix styling left visible.
- No arbitrary gradients, glows, pill overload, or decorative noise.
- No desktop layout merely scaled down for mobile.

Visual acceptance:

- The owner approves the selected concept before feature implementation.
- The primitive gallery demonstrates the intended finish.
- Final screenshots and a motion capture are reviewed at cutover.

## 4. Routing and shell

Routes:

| Path | Route | Loading strategy |
|---|---|---|
| `/` | Home | Eager shell, lazy route content |
| `/play` | Play | Lazy route and board chunk |
| `/watch` | Watch | Lazy route, charts, and live grid |
| `/about` | About | Lazy route |

Router requirements:

- Use React Router with one router instance and route objects in `app/`.
- Use lazy route modules and route-level error boundaries.
- Preserve direct-link and hard-refresh behavior through the server fallback.
- Unknown paths render a not-found route with links to Home and Play.
- Navigation does not recreate the WebSocket singleton.
- Route teardown releases feature-specific subscriptions and timers.
- Document title and main heading update on navigation.
- No nested `<main>` landmarks.

## 5. State architecture

### 5.1 Store boundaries

Use small external stores (Zustand) with selector-based React bindings. Stores
remain plain TypeScript modules so protocol and state tests do not need a
component tree.

- `session`: server reachability, socket status, and global errors.
- `settings`: theme, motion, sound if added, and board preferences.
- `play`: active game identity, capability, snapshot, orientation, selection,
  pending mutation, and demo state.
- `watch`: lobby, run-scoped live games, finishes, and journal window.
- `metrics`: latest metrics, checkpoint list, and freshness metadata.

React components subscribe to narrow selectors. The board and live grid must
not subscribe to the entire store.

### 5.2 Reducer rules

- Server snapshots replace the relevant state atomically.
- Live events apply only when their topic and run identity match.
- A mutation response replaces the game snapshot; it is not merged field-by-field.
- A failed mutation leaves the last authoritative snapshot intact.
- UI-only state (selection, dialogs, hover) never enters server payloads.
- Derived values are computed from explicit state, not hidden mutable objects.
- Timers and socket callbacks dispatch store actions rather than mutating
  components.
- Selectors return stable references where practical to avoid render churn.
- Server state is not copied into component-local state.

### 5.3 Persistence rules

Persist only:

- Theme and board preferences.
- Optional non-sensitive UI preferences.

Never persist:

- Capability tokens.
- Private game snapshots.
- WebSocket sequence state across a full page reload.
- Personal or secret data.

## 6. Task breakdown — foundation

### FND-001 — isolated workspace and CI

Priority: P0
Owner: platform
Files: `web-next/package.json`, `web-next/vite.config.ts`,
`web-next/tsconfig.json`, `.github/workflows/ci.yml`,
`web-next/scripts/check-no-legacy-imports.mjs`
Depends on: none

Implementation:

1. Scaffold React, Vite, and TypeScript.
2. Add Motion, Radix primitives, Zod, and small external stores.
3. Add Vitest, React Testing Library, and Playwright.
4. Add `typecheck`, `test`, `build`, and `e2e` scripts.
5. Add a CI job that installs and builds only `web-next/`.
6. Add a check that fails on imports or references to `web/` and `web-react/`.
7. Keep the existing web job unchanged until cutover.
8. Document the temporary two-workspace arrangement.

Tests to add:

- A fixture import from `../web/src` fails the boundary check.
- A clean `web-next/` passes the boundary check.

Acceptance:

- Both old and new workspaces build independently in CI.
- The new workspace has no legacy dependency.

Rollback:

- Remove the `web-next/` CI job and directory; production is unaffected.

### FND-002 — design tokens and themes

Priority: P0
Owner: design
Files: `web-next/src/design/**`, `web-next/src/lib/state/settings.ts`
Depends on: FND-001

Implementation:

1. Define the token taxonomy and light/dark themes.
2. Add typography, spacing, motion, and breakpoint scales.
3. Produce high-fidelity desktop and mobile visual concepts.
4. Implement theme initialization before first paint.
5. Persist only the theme preference under a new key.
6. Add reduced-motion and contrast rules.

Tests to add:

- Theme preference round-trips.
- Invalid stored theme values fall back safely.
- Theme changes preserve application state.

Acceptance:

- No old font, color, or theme name is present.
- Both themes meet the contrast baseline.

Rollback:

- Revert the token/theme files; no feature dependency exists yet.

### FND-003 — UI primitives

Priority: P0
Owner: design
Files: `web-next/src/components/ui/**`,
`web-next/src/components/feedback/**`
Depends on: FND-002

Implementation:

1. Wrap Radix primitives with project-specific styling and APIs.
2. Build button, icon button, field, select, dialog, tabs, toast, tooltip,
   badge, card, spinner, skeleton, and empty-state primitives.
3. Give every primitive explicit interaction states.
4. Add keyboard and focus behavior.
5. Add centralized Motion variants for overlays and feedback.
6. Add a primitive gallery route available only in development/test builds.

Tests to add:

- Dialog focus trap and restoration.
- Toast queue bound and announcement behavior.
- Disabled/loading controls do not emit actions.

Acceptance:

- Primitives have no feature imports.
- Keyboard and touch interaction works without feature context.
- The gallery demonstrates the approved premium visual direction.

Rollback:

- Remove the primitive gallery and unused primitives.

### FND-004 — router and application shell

Priority: P0
Owner: platform
Files: `web-next/src/app/**`, `web-next/src/routes/**`,
`web-next/src/main.tsx`, `web-next/index.html`
Depends on: FND-002, FND-003

Implementation:

1. Implement React Router route objects and metadata.
2. Add responsive navigation, footer, and connection indicator.
3. Add route-level lazy loading and error boundaries.
4. Add not-found handling and document-title updates.
5. Ensure route teardown calls feature cleanup.

Tests to add:

- Direct route resolution and unknown-route fallback.
- Back/forward navigation updates the active route.
- Route changes do not recreate the socket singleton.

Acceptance:

- All routes render with one main landmark.
- Hard-refresh behavior is covered by the server fallback test.

Rollback:

- Revert to the scaffold shell; no production impact.

### FND-005 — REST client and schemas

Priority: P0
Owner: platform
Files: `web-next/src/lib/api/client.ts`,
`web-next/src/lib/api/errors.ts`, `web-next/src/lib/api/rest.ts`,
`web-next/src/lib/schemas/**`, `web-next/tests/api/**`,
`web-next/tests/schemas/**`
Depends on: FND-001

Implementation:

1. Implement the request wrapper with credentials and token header support.
2. Define typed errors for HTTP and network failures.
3. Add Zod schemas for health, game, archive, metrics, and checkpoints.
4. Infer TypeScript types from schemas where practical.
5. Normalize archive `id`/`game_id` aliases.
6. Keep PGN as a text response.
7. Redact tokens and private payloads from diagnostics.

Tests to add:

- Success, HTTP error, non-JSON error, and network failure mapping.
- Token header is sent only to the intended API origin.
- Malformed payloads are rejected before entering stores.
- Legacy archive rows normalize to one identity.

Acceptance:

- No caller handles raw `fetch` directly.
- Error messages are safe to display and log.

Rollback:

- Keep the client isolated; no feature depends on it until Play/Watch.

### FND-006 — WebSocket state machine and subscriptions

Priority: P0
Owner: platform
Files: `web-next/src/lib/api/socket.ts`,
`web-next/src/lib/api/subscriptions.ts`,
`web-next/tests/api/socket.test.ts`,
`web-next/tests/api/subscriptions.test.ts`
Depends on: FND-005

Implementation:

1. Implement explicit connection states and transitions.
2. Implement subscribe/unsubscribe with a topic registry.
3. Track per-topic sequence and last-message time.
4. Add capped backoff and visibility-aware stale detection.
5. Make `open` resubscribe each topic once.
6. Make teardown idempotent and invalidate stale socket callbacks.
7. Expose status and message streams to stores.

Tests to add:

- Connect, disconnect, reconnect, and backoff transitions.
- Duplicate subscribe calls produce one registry entry.
- Reconnect restores all topics once.
- Stale train topic forces reconnect only when visible.
- `destroy` leaves no timers, listeners, or handlers.
- A retired socket cannot emit into the current state.

Acceptance:

- Connection behavior is deterministic under fake timers.
- No component owns a raw WebSocket.

Rollback:

- Keep the socket module behind the session store; features remain unimplemented.

## 7. Task breakdown — Play

### PLAY-001 — game lifecycle state machine

Priority: P0
Owner: play
Files: `web-next/src/lib/state/play.ts`,
`web-next/src/lib/schemas/play.ts`, `web-next/tests/state/play.test.ts`
Depends on: FND-005, FND-006

Implementation:

1. Model `idle`, `starting`, `active`, `mutating`, `finished`, and `error`.
2. Store game identity, capability, snapshot, orientation, selection, and pending
   mutation as explicit state.
3. Apply new-game and mutation responses as atomic snapshot replacements.
4. Serialize move, undo, and resign requests.
5. Treat server `status`, `winner`, and `reason` as authoritative.
6. Clear selection and pending state on game replacement.
7. Expose derived view models for board, controls, and status copy.

Tests to add:

- New game transitions through starting to active.
- A move response replaces the snapshot.
- Concurrent mutation attempts are rejected or queued deterministically.
- A failed mutation preserves the last authoritative snapshot.
- Server-finished states are not re-derived from FEN.
- Abandoned games cannot be undone when the server forbids it.

Acceptance:

- Components never call REST directly.
- The human cannot act for the opponent.

Rollback:

- Disable the Play route; foundation remains usable by Watch.

### PLAY-002 — board renderer and interaction

Priority: P0
Owner: play
Files: `web-next/src/components/board/**`,
`web-next/src/lib/chess/orientation.ts`,
`web-next/tests/chess/orientation.test.ts`
Depends on: FND-003, PLAY-001

Implementation:

1. Render an 8 by 8 board with pieces, coordinates, last move, check, and legal
   targets.
2. Support click-click and pointer drag with explicit touch-action behavior.
3. Keep orientation independent from the human's assigned color.
4. Add a promotion picker with all legal choices.
5. Expose a keyboard move interface and text alternative.
6. Animate only transform/opacity and honor reduced motion.
7. Avoid layout reads during pointermove.

Tests to add:

- Square mapping for white and black orientation.
- Legal target selection and cancellation.
- Promotion choice maps to the correct UCI suffix.
- Keyboard move flow emits the same action as pointer flow.
- Opponent pieces are not selectable.

Acceptance:

- Board interaction is smooth at mobile and desktop sizes.
- No board rule is inferred from CSS or DOM position.

Rollback:

- Replace the board with a static position view while keeping Play state.

### PLAY-003 — Play page and controls

Priority: P1
Owner: play
Files: `web-next/src/features/play/**`,
`web-next/src/routes/PlayRoute.tsx`, `web-next/e2e/play.spec.ts`
Depends on: PLAY-001, PLAY-002

Implementation:

1. Build new-game controls for color, opponent, and strength.
2. Freeze the active game's displayed identity after creation.
3. Add undo, resign, flip, move list, status, and PGN controls.
4. Show pending and error states without losing the board.
5. Provide direct recovery from expired/invalid capability.
6. Lay out board and controls for phone, tablet, and desktop.

Tests to add:

- Start as white, black, and random.
- Move, illegal move, undo, resign, and flip.
- Promotion through the picker.
- Finished game shows server result and reason.
- Changing setup controls does not relabel an active game.

Acceptance:

- Primary actions are reachable without hover.
- No control overlaps the board at 320 px.

Rollback:

- Hide the route from navigation; retain tested modules.

### PLAY-004 — offline demo mode

Priority: P1
Owner: play
Files: `web-next/src/lib/chess/demo.ts`,
`web-next/src/lib/state/play.ts`,
`web-next/tests/chess/demo.test.ts`
Depends on: PLAY-001, PLAY-002

Implementation:

1. Implement a local demo engine behind the same play interface as live mode.
2. Respect the human's selected color for both sides.
3. Schedule and cancel demo replies deterministically.
4. Mirror undo and resignation semantics without claiming server authority.
5. Label demo mode clearly and provide a retry-to-live action.

Tests to add:

- Human can move as black.
- Demo engine only moves its own color.
- Undo restores the human's turn.
- Route teardown cancels pending demo timers.

Acceptance:

- Demo mode never calls the live API.
- The UI never presents demo results as server-backed.

Rollback:

- Disable demo mode and show a clear offline state.

### PLAY-005 — PGN, archive, and session recovery

Priority: P1
Owner: play
Files: `web-next/src/features/play/**`,
`web-next/src/lib/api/rest.ts`, `web-next/e2e/play.spec.ts`
Depends on: PLAY-003

Implementation:

1. Export PGN with the active capability.
2. Handle missing, expired, and rotated capabilities.
3. Restore a game from its ID when the capability is available.
4. Clear stale game state on 404.
5. Refresh the snapshot on conflict responses.

Tests to add:

- PGN success and authorization failure.
- Expired token produces a recoverable state.
- 404 clears the stale game.
- 409 refreshes the snapshot before further input.

Acceptance:

- No token appears in URLs, logs, or persisted state.
- Recovery does not duplicate moves or subscriptions.

Rollback:

- Disable PGN/recovery entry points while retaining core play.

## 8. Task breakdown — Watch and content

### WATCH-001 — run-scoped watch reducer

Priority: P0
Owner: watch
Files: `web-next/src/lib/state/watch.ts`,
`web-next/src/lib/schemas/watch.ts`,
`web-next/tests/state/watch.test.ts`
Depends on: FND-006

Implementation:

1. Model lobby snapshot, live games keyed by run and slot, finishes, and journal.
2. Replace state from subscribe-time snapshots before applying live events.
3. Require run identity on `live` and `game_end` events.
4. Ignore events for unknown or retired runs.
5. Deduplicate journal backlog using stable line content and source identity.
6. Bound live games, finishes, and journal entries.
7. Expose connection and freshness view models separately from data.

Tests to add:

- Snapshot replacement clears stale games.
- A trainer restart cannot merge old and new run state.
- Unscoped or malformed events are rejected.
- Replayed backlog lines do not duplicate.
- Bounds evict the oldest entries deterministically.

Acceptance:

- Watch state is deterministic under a recorded event sequence.
- No component parses raw WS payloads.

Rollback:

- Disable Watch route; keep the tested reducer for later use.

### WATCH-002 — live game grid and boards

Priority: P1
Owner: watch
Files: `web-next/src/features/watch/**`,
`web-next/src/components/board/**`, `web-next/e2e/watch.spec.ts`
Depends on: WATCH-001, PLAY-002

Implementation:

1. Render active games as compact read-only boards.
2. Show side to move, last move, result, and run identity.
3. Reuse board presentation without enabling play controls.
4. Add a focused game view for small screens.
5. Avoid rerendering the whole grid for one board update.
6. Show explicit empty and disconnected states.

Tests to add:

- Multiple games render independently.
- One game update does not reset another game's board.
- Finished games leave the live grid and appear in finishes.
- Mobile focused view preserves the selected game.

Acceptance:

- Live boards are read-only.
- A stale connection never appears as live.

Rollback:

- Fall back to a list of game summaries without boards.

### WATCH-003 — metrics, checkpoints, arena, and journal

Priority: P1
Owner: watch
Files: `web-next/src/features/watch/**`,
`web-next/src/lib/state/metrics.ts`,
`web-next/src/components/charts/**`,
`web-next/tests/state/metrics.test.ts`
Depends on: WATCH-001

Implementation:

1. Parse optional metrics fields defensively.
2. Show source and freshness for metrics.
3. Render checkpoint and arena data without assuming a champion.
4. Build a bounded journal with follow, pause, and resume.
5. Distinguish replayed backlog from live tail.
6. Use lightweight charts with text summaries.
7. Avoid per-frame chart recomputation.

Tests to add:

- Missing optional metrics render as unavailable, not zero.
- Stale metrics are labelled.
- Journal follow pauses when the user scrolls away.
- Backlog and live lines deduplicate.
- Chart data handles empty and malformed series.

Acceptance:

- No metric is presented with false precision.
- Journal DOM size remains bounded.

Rollback:

- Hide individual panels; retain live games.

### WATCH-004 — connection, stale, and empty states

Priority: P1
Owner: watch
Files: `web-next/src/features/watch/**`,
`web-next/src/lib/state/session.ts`,
`web-next/e2e/watch.spec.ts`
Depends on: WATCH-001, FND-006

Implementation:

1. Distinguish server unreachable, socket connecting, open, stale, and closed.
2. Show last successful update time.
3. Clear live presentation on disconnect.
4. Offer retry without recreating the app.
5. Preserve the last good snapshot only when clearly labelled stale.

Tests to add:

- Disconnect clears live indicators.
- Reconnect restores snapshots and subscriptions.
- Stale train heartbeat triggers recovery.
- Empty lobby and empty journal have useful copy.

Acceptance:

- A disconnected client never claims to be live.
- Recovery does not duplicate subscriptions.

Rollback:

- Use a simple connection banner and disable auto-recovery UI.

### CONT-001 — Home and About

Priority: P2
Owner: content
Files: `web-next/src/features/home/**`,
`web-next/src/features/about/**`,
`web-next/src/routes/HomeRoute.tsx`,
`web-next/src/routes/AboutRoute.tsx`
Depends on: FND-004

Implementation:

1. Write new product copy and route structure.
2. Explain Play, Watch, demo mode, and training status.
3. Surface real availability without inventing metrics.
4. Remove obsolete stack and deployment claims.
5. Add responsive content layouts and metadata.

Tests to add:

- Routes render without backend data.
- Links reach Play and Watch.
- Unavailable metrics show an honest fallback.

Acceptance:

- No old theme or product language remains.
- Content is readable at 320 px and desktop widths.

Rollback:

- Revert to minimal static content.

## 9. Task breakdown — quality and security

### QA-001 — unit and contract harness

Priority: P0
Owner: QA
Files: `web-next/tests/**`, `web-next/package.json`,
`.github/workflows/ci.yml`
Depends on: FND-005, FND-006

Implementation:

1. Configure Vitest for pure TypeScript, store, and React component tests.
2. Add React Testing Library for primitive and feature interaction tests.
3. Add fake timers and a controllable WebSocket test double.
4. Add REST fixtures for success and error payloads.
5. Run tests in CI with coverage for protocol and state modules.
6. Keep tests independent of the developer's local services.

Tests to add:

- API error and schema suites.
- Socket lifecycle and subscription suites.
- Play and Watch reducer suites.
- Demo chess behavior suite.

Acceptance:

- Protocol and state tests need no browser.
- A regression in token handling, run scoping, or reconnect fails CI.

Rollback:

- Keep tests as documentation; do not delete coverage to make a PR pass.

### QA-002 — Playwright browser suite

Priority: P0
Owner: QA
Files: `web-next/e2e/**`, `web-next/playwright.config.ts`,
`.github/workflows/ci.yml`
Depends on: PLAY-003, WATCH-002, CONT-001

Implementation:

1. Run against a deterministic test server and isolated database.
2. Capture console errors, page errors, and failed requests.
3. Use API fixtures for repeatable game and metrics states.
4. Run Chromium mobile and desktop projects.
5. Store traces and screenshots on failure.
6. Avoid arbitrary sleeps; wait on visible state or network conditions.

Tests to add:

- Shell navigation, direct links, and not-found route.
- New game, move, illegal move, undo, resign, and PGN.
- White, black, and random starts.
- Promotion picker.
- Offline demo and retry-to-live.
- Watch snapshot, live update, reconnect, and trainer restart.
- Token expiry and recovery.

Acceptance:

- Browser tests are deterministic across repeated CI runs.
- Failures include a trace and screenshot.

Rollback:

- Quarantine only the flaky test with an issue; keep the feature gate visible.

### QA-003 — visual, responsive, and accessibility sweep

Priority: P1
Owner: QA/design
Files: `web-next/e2e/accessibility.spec.ts`,
`web-next/e2e/visual.spec.ts`, `web-next/e2e/fixtures/**`
Depends on: QA-002

Implementation:

1. Capture every route at 320, 375, 540, 768, 1024, 1280, 1440, and 1920 px.
2. Check horizontal overflow and clipped interactive controls.
3. Run automated accessibility checks.
4. Add keyboard-only play and dialog flows.
5. Test reduced motion and both themes.
6. Capture motion for route, dialog, toast, and board transitions.
7. Review screenshots and motion manually against the approved concept.
8. Record visual defects, not just functional failures.

Tests to add:

- No horizontal overflow at any matrix size.
- No unnamed buttons or form controls.
- Focus trap and restoration.
- Keyboard move flow.
- Reduced-motion behavior.
- Light and dark contrast checks.

Acceptance:

- Zero console errors and failed requests.
- Zero critical or serious automated accessibility violations.
- Screenshots and motion are reviewed, not merely generated.
- No default Radix or template styling is visible.
- The owner approves the visual result.

Rollback:

- Block cutover until visual and accessibility defects are resolved.

### QA-004 — performance budgets

Priority: P1
Owner: platform/QA
Files: `web-next/vite.config.ts`, `web-next/scripts/**`,
`web-next/e2e/performance.spec.ts`, `.github/workflows/ci.yml`
Depends on: QA-002

Implementation:

1. Set initial and per-route JavaScript/CSS budgets.
2. Fail CI when budgets are exceeded without an approved update.
3. Measure route transition, Motion, and board interaction responsiveness.
4. Verify narrow store selectors prevent unrelated React rerenders.
5. Bound journal, finishes, and live-game collections.
6. Check listener and timer cleanup after repeated navigation.

Tests to add:

- Bundle budget check.
- Repeated navigation does not increase listener counts.
- A long journal fixture keeps DOM nodes bounded.
- A multi-game fixture updates only affected boards.
- Store updates do not rerender unrelated routes or panels.
- Motion remains smooth without layout thrash.

Acceptance:

- Initial JavaScript target: at most 250 KB gzip.
- Initial CSS target: at most 40 KB gzip.
- No unbounded growth during a long Watch session.

Rollback:

- Treat budget changes as explicit reviewed decisions, not silent edits.

### SEC-001 — frontend security review

Priority: P0
Owner: platform/security
Files: `web-next/src/lib/api/**`, `web-next/src/lib/state/**`,
`web-next/src/lib/utils/logger.ts`, `web-next/tests/**`
Depends on: FND-006, PLAY-005

Implementation:

1. Review token flow from new-game response through REST and WS.
2. Verify tokens never enter URLs, storage, logs, or error messages.
3. Ensure server text renders through escaped React text bindings.
4. Avoid `dangerouslySetInnerHTML` for server-provided content.
5. Validate external links and use safe rel attributes.
6. Confirm cookies use the server's supported attributes.

Tests to add:

- Token redaction in logs and errors.
- Malicious journal text renders as text.
- Cross-origin API base does not receive the token.
- Stored settings contain no capability.

Acceptance:

- No capability appears in persistent storage or diagnostics.
- No untrusted HTML injection path exists.

Rollback:

- Block cutover on any token or injection finding.

## 10. Task breakdown — cutover and removal

### CUT-001 — delete legacy clients and promote the rebuild

Priority: P0
Owner: platform
Files: `web/**`, `web-react/**`, `web-next/**`
Depends on: PLAY-005, WATCH-004, CONT-001, QA-001, QA-002, QA-003,
QA-004, SEC-001

Implementation:

1. Confirm all parity and quality gates pass in `web-next/`.
2. Delete `web/` and `web-react/` in the cutover branch.
3. Move `web-next/` to `web/`.
4. Update package names, paths, and scripts.
5. Remove old fonts, assets, theme names, and review logs.
6. Verify no source reference to `web-react/` or `web-next/` remains.

Tests to add:

- A repository search finds no legacy client paths.
- The new `web/` builds from a clean checkout.
- The old static-mount rejection tests still pass.

Acceptance:

- Exactly one frontend directory remains.
- No compatibility layer or old asset survives.

Rollback:

- Revert the cutover commit; the previous `web/` and `web-react/` return intact.

### CUT-002 — CI, server, and documentation cutover

Priority: P0
Owner: platform
Files: `.github/workflows/ci.yml`, `server/main.py`,
`server/config.py`, `tests/test_api_hardening.py`, `README.md`,
`docs/UPGRADE_PLAN.md`, `docs/TODO.md`, `docs/plans/**`
Depends on: CUT-001

Implementation:

1. Point the web CI job at the promoted `web/`.
2. Run typecheck, unit, browser, build, and artifact verification in CI.
3. Keep the server's canonical artifact checks.
4. Rename Svelte-specific server helper/test language to framework-neutral SPA
   terminology.
5. Update README and architecture docs to describe the new React client.
6. Mark old frontend plans as historical rather than current.
7. Update the TODO with cutover status and rollback point.

Tests to add:

- CI builds the promoted path.
- Server serves the new React artifact.
- A stale/non-canonical artifact is rejected.
- Server helper/test names no longer imply Svelte.
- Documentation references resolve.

Acceptance:

- No CI job references `web-next/` or `web-react/`.
- The production artifact is the one tested by Playwright.

Rollback:

- Revert CI/docs with the cutover PR.

### CUT-003 — production verification and observation

Priority: P0
Owner: QA/platform
Files: `web/e2e/**`, `docs/reviews/**`, `docs/TODO.md`
Depends on: CUT-002

Implementation:

1. Run the full browser suite against the production build.
2. Verify direct links, assets, manifest, and cache behavior.
3. Exercise play, watch, reconnect, and offline flows.
4. Capture the final screenshot matrix and console/network log.
5. Capture motion for route, dialog, toast, and board transitions.
6. Record the rollback commit and observation window.
7. Keep the old artifact available only through git/history, not a parallel
   production path.

Tests to add:

- Production smoke suite.
- Static mount and SPA fallback tests.
- Asset MIME/404 checks.
- Final mobile and desktop screenshot review.
- Final motion review against the approved concept.

Acceptance:

- No console errors, failed requests, or stale live state.
- The owner approves the production UI.
- Rollback instructions are recorded.

Rollback:

- Revert CUT-001/CUT-002 and redeploy the previous artifact.

### REL-001 — post-rebuild cleanup

Priority: P2
Owner: platform
Files: `docs/TODO.md`, `docs/plans/**`, `package-lock.json`,
`web/package-lock.json`
Depends on: CUT-003

Implementation:

1. Remove obsolete dependencies and lockfile entries.
2. Archive rebuild-specific test fixtures that are no longer useful.
3. Record measured bundle and browser results.
4. Triage post-parity feature requests separately.
5. Resume maintenance automation only on owner instruction.

Tests to add:

- Clean install from lockfiles.
- No references to removed packages or paths.

Acceptance:

- The repository has one frontend dependency graph.
- Follow-up work is tracked as new tickets, not hidden in the rebuild.

Rollback:

- Restore a removed dependency only through a new reviewed PR.

## 11. Parity checklist

The old clients are not the specification, but they reveal behaviors that users
may rely on. Each item must be explicitly accepted, replaced, or rejected before
cutover.

### 11.1 Shell and session

- [ ] Home, Play, Watch, and About routes.
- [ ] Direct links and hard refresh.
- [ ] Theme preference and system default.
- [ ] Server health and socket status.
- [ ] Safe handling of malformed server payloads.
- [ ] Route teardown without leaked listeners or timers.

### 11.2 Play

- [ ] White, black, and random starts.
- [ ] Fool, Stockfish, and NN opponent options where available.
- [ ] Strength selection and active-game identity freeze.
- [ ] Click and drag movement.
- [ ] Legal targets and turn ownership.
- [ ] Promotion picker.
- [ ] Check, mate, stalemate, draw, resignation, and abandonment.
- [ ] Undo, including server-supported finished-game take-backs.
- [ ] Board flip independent of assigned color.
- [ ] Move list and PGN export.
- [ ] Capability handling and recovery.
- [ ] Offline demo with correct color ownership.
- [ ] Reconnect and stale-session recovery.

### 11.3 Watch

- [ ] Lobby snapshot and active games.
- [ ] Run-scoped live games and finishes.
- [ ] Metrics source and freshness.
- [ ] Checkpoint and arena displays.
- [ ] Journal backlog, live tail, dedupe, and bounds.
- [ ] Reconnect, resubscribe, and stale detection.
- [ ] Empty, disconnected, and error states.
- [ ] Read-only live boards.

### 11.4 Content and operations

- [ ] New Home and About content.
- [ ] No obsolete stack or deployment claims.
- [ ] Single-origin production serving.
- [ ] Canonical artifact verification.
- [ ] CI unit, browser, build, and static checks.

## 12. Browser and viewport matrix

| Area | Chromium desktop | Chromium mobile | Required evidence |
|---|---|---|---|
| Shell routes | 1280, 1440, 1920 | 320, 375, 540 | Screenshots, console/network log |
| Play | 1280, 1440 | 320, 375, 768 | Interaction trace, screenshots |
| Watch | 1280, 1440 | 320, 375, 768 | Reconnect trace, screenshots |
| Themes | All routes | All routes | Light/dark screenshots |
| Accessibility | Keyboard and reduced motion | Touch targets | Automated report plus manual notes |

Additional rules:

- Test direct navigation to every route.
- Capture console errors, page errors, and failed requests.
- Use traces on retry; do not hide flakiness with arbitrary sleeps.
- Review screenshots manually and file defects before cutover.

## 13. Ownership and integration

| Owner | Primary paths | May not edit without integration note |
|---|---|---|
| Design | `design/**`, `components/ui/**`, `components/feedback/**` | Feature stores and API modules |
| Platform | `app/**`, `lib/api/**`, `lib/schemas/**`, CI | Play/Watch feature components |
| Play | `features/play/**`, `components/board/**`, `lib/chess/**` | Watch reducers and design tokens |
| Watch | `features/watch/**`, `components/charts/**`, watch/metrics stores | Play state and API transport |
| Content | `features/home/**`, `features/about/**`, docs copy | Protocol and state modules |
| QA | `tests/**`, `e2e/**`, test fixtures | Production behavior without a defect ticket |

Integration rules:

- One concern per PR.
- Shared contract changes land before consumers.
- Rebase on the latest foundation before requesting review.
- Do not reformat another owner's files.
- Cross-owner fixes are called out in the PR body.

## 14. Cutover checklist

Before opening the cutover PR:

- [ ] All P0 and P1 tasks are complete.
- [ ] Parity checklist is signed off.
- [ ] Unit, contract, browser, visual, accessibility, and security gates pass.
- [ ] Bundle budgets pass.
- [ ] The owner has approved the visual direction, screenshots, and motion
      review.
- [ ] Rollback commit and redeploy steps are written down.
- [ ] No open P0/P1 frontend defects remain.

Cutover PR contents:

- [ ] Delete `web/`.
- [ ] Delete `web-react/`.
- [ ] Move `web-next/` to `web/`.
- [ ] Update CI and artifact verification.
- [ ] Update server-facing docs and README.
- [ ] Update TODO and review notes.
- [ ] Include before/after bundle and test evidence.

After merge:

- [ ] Confirm the production artifact is the new build.
- [ ] Run production smoke tests.
- [ ] Verify direct links and static assets.
- [ ] Observe one full play and watch session.
- [ ] Record any follow-up as new tickets.

## 15. Definition of done

- Exactly one frontend directory remains: `web/`.
- No legacy source, assets, theme names, or compatibility shims remain.
- No import or documentation path references `web-react/` or `web-next/`.
- The new app satisfies the parity checklist.
- All quality gates pass in CI.
- The server serves the new build and rejects stale artifacts.
- The owner has approved the visual result, including motion and both themes.
- The interface meets the visual excellence bar at mobile and desktop sizes.
- The rollback point and observation results are documented.
- Follow-up features are separate tickets.
- Maintenance automation remains paused until explicitly resumed.

## 16. Open decisions

1. Visual direction: sleek modern chess club, light and dark; the owner selects
   the final high-fidelity concept.
2. Framework: React + Vite + TypeScript (decided).
3. UI stack: custom CSS, Motion, and wrapped Radix primitives (decided).
4. Analysis surface: deferred unless the owner adds it to parity scope.
5. Sound: deferred; no audio asset is part of the rebuild baseline.
6. Runtime verification window: CI artifacts are the default; a local browser
   session requires an explicit owner-approved window.