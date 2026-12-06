# Fool's Gambit — Frontend Rebuild High-Level Plan

Date: 2026-12-06
Status: proposed
Scope: complete replacement of both existing frontend lineages with a new React client
Companion: [Technical implementation plan](2026-12-06-frontend-rebuild-technical.md)
Source baseline: `19ba11a` (green `main` after PR #259)
Owner directive: destroy the existing frontend and rebuild it from scratch
Execution constraint: static review/editing while the owner is using the machine;
runtime verification happens in CI or an explicitly scheduled browser window

## 1. Purpose

This plan replaces the Fool's Gambit web client as a product, not as a reskin.
The current canonical Svelte app and the legacy React app will both leave the
working tree. The replacement will be a new React application with a new visual
identity, component model, state architecture, test suite, and delivery pipeline.
The new React app is a clean-sheet implementation, not a revival of `web-react/`.

The backend is not the subject of this rebuild. Its REST and WebSocket contracts
are the stable boundary. The new client must preserve the useful behavior that
exists today while removing the accumulated design and implementation debt.

The plan has five outcomes:

1. Delete both existing frontend lineages from the final tree.
2. Establish a distinctive, accessible, responsive design system.
3. Rebuild Play, Watch, Home, and About against the existing server contracts.
4. Make protocol behavior and UI state testable without a browser.
5. Cut over atomically, with a one-PR rollback and no stale artifact ambiguity.

## 2. Executive summary

The current frontend has two problems that incremental cleanup will not solve.

First, the product still carries the visual and structural decisions of earlier
iterations. The canonical app is concentrated in a few large files: the Watch
view is about 77 KB, global CSS about 42 KB, the board about 25 KB, and the game
store about 21 KB. Those files mix layout, protocol handling, state transitions,
and presentation. The legacy React client remains in the repository even though
it is not served, creating a second implementation to reason about.

Second, the frontend has no independent test harness. CI can type-check and build
it, but reconnect behavior, run-scoped live state, token handling, and game
transitions are verified indirectly or by manual browser sweeps. A clean rebuild
can make those behaviors explicit and testable from the beginning.

The replacement will be built in an isolated `web-next/` workspace using React,
Vite, and TypeScript. It may not import from either old client. A sequence of
additive PRs will build the new app while the current site remains live. The
final cutover PR will delete `web/` and `web-react/`, rename `web-next/` to
`web/`, and switch CI and serving to the new artifact. Reverting that one PR
restores the previous frontend.

## 3. Current-state baseline

### 3.1 Canonical client

- Location: `web/`.
- Stack: Svelte 5, Vite 7, TypeScript, Tailwind 4, `chess.js`.
- Routes: Home, Play, Watch, About, with client-side path handling.
- Build output: `web/dist`, including `assets/` and a build manifest.
- Server mount contract: `server/main.py` serves the build only when
  `index.html` contains the expected `id="app"` mount element and the manifest
  is valid when present.
- Current source includes a custom SVG board, demo and live play, a Watch
  dashboard, theme switching, and a hand-written WebSocket client.

### 3.2 Legacy client

- Location: `web-react/`.
- Stack: React, Vite, TypeScript.
- It is not the canonical served client.
- It still contains a second implementation of API, WebSocket, play, watch, and
  analysis behavior. Keeping it creates maintenance and review ambiguity.

### 3.3 Stable server boundary

The rebuild will treat these as contracts, not implementation suggestions:

- REST under `/api` for health, play, archive, PGN, metrics, checkpoints, and
  optional analysis.
- WebSocket at `/ws` with `lobby`, `train`, and `game:{id}` topics.
- Server-authoritative game state and terminal status.
- Capability tokens for private game state and mutations.
- HTTP-only cookie support plus `X-Play-Token` header support.
- Sequence-numbered server messages and subscribe-time snapshots.
- Run-scoped live/game-end events.
- Single-origin static serving from `web/dist`.

### 3.4 Verified delivery constraints

- `main` is green at `19ba11a`.
- CI currently runs Python/ORT tests, Rust tests and Clippy, Svelte checking and
  build, and Windows script checks.
- The owner has paused the continuous maintenance automation.
- No local project execution is required for this planning phase.
- Runtime claims must come from CI or an explicitly scheduled browser session.

## 4. Goals

### 4.1 Product goals

- Deliver a premium, modern, sleek interface with a distinctive point of view,
  not a palette swap or a generic admin template.
- Use precise typography, disciplined spacing, restrained color, crisp board
  artwork, and fluid, purposeful motion.
- Make Play and Watch feel like one coherent product.
- Make primary actions obvious on phone and desktop.
- Preserve the useful current behavior: live play, demo fallback, spectating,
  training visibility, archives, PGN, and connection recovery.
- Give every loading, empty, offline, error, and finished state an intentional
  presentation.
- Make the interface understandable without prior knowledge of the training
  system.

### 4.2 Engineering goals

- No source, style, asset, or state-management dependency on either old client.
- One canonical frontend directory after cutover.
- Explicit state machines for connection and game lifecycle.
- Runtime validation at the server boundary.
- Unit-testable protocol and state logic.
- Route-level code splitting and bounded rendering work.
- Accessible keyboard and touch interaction from the first implementation.
- Deterministic CI build and browser verification.

### 4.3 Delivery goals

- Keep the existing site functional until the cutover PR.
- Keep each PR reviewable and independently revertible.
- Make the final deletion unambiguous: no `web-react/`, no `web-next/`, no old
  theme names, and no compatibility layer for the old UI.
- Make rollback a single revert of the cutover PR.

## 5. Non-goals

- No backend API redesign.
- No training, matchmaking, or rating-algorithm changes.
- No new chess rules implementation; `chess.js` remains a dependency.
- No new product surface such as analysis, accounts, chat, or tournaments unless
  explicitly added after parity.
- No Next.js or other meta-framework; this is a client-rendered SPA served by
  FastAPI.
- No prebuilt theme, template skin, or generic component-library appearance.
- No attempt to preserve the old visual design or theme names.
- No copying of old components "temporarily" into the new app.
- No local training, benchmark, or GPU work as part of this project.
- No deletion of historical plans, audits, or git history.

## 6. Guiding principles

1. Clean sheet means clean dependencies. `web-next/` cannot import old code.
2. The server is authoritative for live game state.
3. Protocol behavior is a feature, not an implementation detail.
4. UI state and server state are separate concepts.
5. Every asynchronous surface has loading, empty, error, and success states.
6. Accessibility is built into primitives, not added after visual completion.
7. Mobile layout is designed first, then expanded; it is not a desktop shrink.
8. Motion explains state changes and respects reduced-motion preferences.
9. No runtime claim without CI output or a recorded browser session.
10. The final tree has one frontend and one deployment path.
11. The old app remains available on `main` until the replacement is complete.
12. Rollback is designed before cutover begins.

## 7. Decisions and defaults

The framework and visual ambition are locked: React, with a premium, modern,
sleek interface. The specific high-fidelity concept remains the main owner
choice before implementation starts.

| Decision | Choice | Reason |
|---|---|---|
| Framework | React + Vite + TypeScript | Best ecosystem for polished UI, accessible primitives, animation, and long-term maintenance |
| Meta-framework | None; client-rendered SPA | FastAPI already owns serving; Next.js would add unnecessary complexity |
| Visual direction | Sleek modern chess club: precise typography, high contrast, one strong accent, light and dark modes | Premium, distinctive, and clearly departs from the old tarot/sepia identity |
| Styling | Hand-authored CSS tokens and component styles | Full art direction; no inherited Tailwind/global-CSS structure |
| UI primitives | Radix primitives wrapped in our own components | Accessible behavior without a generic visual theme |
| Animation | Motion with centralized variants | Fluid, consistent transitions and microinteractions |
| State | Small external stores (Zustand) with selectors | Testable state without provider sprawl or duplicated server state |
| Chess rules | `chess.js` | Battle-tested rules; rebuilding it is not product value |
| Server validation | Zod schemas for REST/WS payloads | Prevents malformed or drifting payloads from corrupting UI state |
| Unit tests | Vitest + React Testing Library | Fast state, component, and protocol tests |
| Browser tests | Playwright in CI | Repeatable route, interaction, and reconnect coverage |
| New features | Deferred until parity | Prevents the rebuild from becoming an open-ended product redesign |
| Runtime verification | CI or a scheduled browser window | Respects the owner's current no-local-load constraint |

The new React app is not a resurrection of `web-react/`. No source, style,
asset, or configuration is carried over from that legacy client.

## 8. Scope of destruction

The cutover removes the following from the working tree:

- `web/src/**`, including all current views, components, stores, styles, and
  assets.
- `web/public/**` and old generated artifacts that belong to the old identity.
- `web-react/**`, including its source, tests, review logs, and build config.
- Old theme names, font packages, mock assets, and documentation references.
- Any temporary `web-next/` path after its contents become the new `web/`.
- Any compatibility shim whose only purpose is to support the old UI.

The cutover preserves:

- The FastAPI server and its API/WS contracts.
- Training, inference, Rust, scripts, and operational tooling.
- Historical audits and plans as historical records.
- The git history of the old frontend.
- The server's ability to reject a non-canonical or stale frontend artifact.

Destruction is a source-tree operation, not a data operation. No database,
checkpoint, run, replay, or user game data is deleted.

## 9. Target experience

### 9.1 Application shell

- Routes: `/`, `/play`, `/watch`, `/about`.
- Direct navigation and hard refresh work for every route.
- A single responsive navigation model with clear current-route indication.
- A global connection indicator that distinguishes server reachability from
  WebSocket health.
- Theme preference persists locally; capability tokens never do.
- Route-level loading and error boundaries prevent one failed panel from
  blanking the application.

### 9.2 Play

- Start a game as white, black, or random.
- Select opponent and strength without changing the identity of an active game.
- Move by click or drag with legal targets and clear turn ownership.
- Promote with an explicit picker; never silently choose a piece.
- Show check, checkmate, stalemate, draw, resignation, abandonment, and
  server-finished states accurately.
- Support undo, resign, board flip, move history, and PGN export.
- Preserve the game capability token in memory and send it through the supported
  cookie/header mechanisms.
- Provide a local demo mode when the backend is unavailable, with the human
  controlling the selected color.
- Recover cleanly from reconnects and stale sessions.

### 9.3 Watch

- Show active games, live positions, training metrics, checkpoints, arena
  results, and the journal.
- Scope live games and `game_end` events to the trainer run that produced them.
- Treat subscribe snapshots as authoritative and live frames as incremental.
- Deduplicate replayed journal lines and distinguish backlog from live tail.
- Detect stale connections, reconnect with backoff, and resubscribe all topics.
- Render useful empty and disconnected states instead of stale boards.
- Bound journal and live-game rendering so long sessions do not grow without
  limit.

### 9.4 Home and About

- Explain the project in plain language.
- Surface current training/availability status without implying false precision.
- Provide direct paths to Play and Watch.
- Document the technology and the difference between the Fool, Stockfish, and
  offline demo modes.
- Remove obsolete claims about the old stack or deployment model.

### 9.5 Visual excellence bar

"Modern and sleek" is a delivery requirement, not a mood-board adjective. The
interface must meet these concrete standards:

- **Distinctive art direction:** a recognizable visual identity that does not
  resemble a default admin dashboard, a component-library demo, or the old
  tarot/sepia client.
- **Typography with intent:** a deliberate display/body/mono pairing, fluid type
  scale, controlled line lengths, and no browser-default text styles.
- **Disciplined composition:** consistent spacing rhythm, strong alignment,
  purposeful negative space, and clear hierarchy at every breakpoint.
- **Restrained color:** one primary accent, semantic colors, and carefully
  tuned light/dark surfaces; no gratuitous gradients or color noise.
- **Premium board presentation:** crisp pieces, legible coordinates, elegant
  legal-move and check indicators, and smooth but subtle piece movement.
- **Purposeful motion:** Motion-powered route, panel, dialog, toast, and board
  transitions with shared timing/easing; no animation that delays input.
- **Polished interaction states:** hover, press, focus, drag, loading, disabled,
- empty, error, and success states are all designed.
- **No generic chrome:** default browser controls, unstyled scrollbars, abrupt
  layout shifts, and placeholder-looking cards are not acceptable.
- **Responsive composition:** mobile is a deliberate layout, not a compressed
  desktop screenshot.
- **Reduced-motion parity:** the interface remains beautiful and complete when
  nonessential animation is disabled.

Visual approval requires reviewed screenshots and a motion capture for each
primary flow. "It works" is not sufficient for cutover.

## 10. Workstreams

### WS-A: Design system and shell

Owner: frontend/design
Primary paths: `web-next/src/design`, `web-next/src/app`,
`web-next/src/components/ui`

Deliverables:

- Design tokens for color, typography, spacing, radii, elevation, motion, and
  breakpoints.
- Light and dark themes with persisted preference.
- Radix-backed primitives wrapped in project-specific components: button, icon
  button, field, select, dialog, tabs, toast, tooltip, badge, card, spinner,
  skeleton, and empty state.
- Centralized Motion variants for route, panel, dialog, toast, and board
  transitions.
- Responsive app shell, navigation, footer, and route error boundaries.
- Visible focus, reduced motion, touch target, and contrast rules.
- A visual-direction board and a primitive gallery that demonstrate the premium
  finish before feature work begins.

Exit gate:

- Primitives render in isolation with keyboard and touch interaction.
- No primitive depends on a feature module or old code.
- The shell works at 320 px and at desktop widths without overflow.

### WS-B: Protocol and state foundation

Owner: frontend/platform
Primary paths: `web-next/src/lib/api`, `web-next/src/lib/state`,
`web-next/src/lib/schemas`

Deliverables:

- Typed REST client with consistent error mapping.
- WebSocket state machine with explicit connection states.
- Subscription registry with sequence tracking and resubscription.
- Runtime schemas for REST and WS payloads.
- Separate stores for session, play, watch, metrics, and settings.
- Deterministic tests for reconnect, stale detection, token handling, and
  run-scoped event reduction.

Exit gate:

- Protocol tests pass without a browser.
- No token is written to local storage, logs, or error messages.
- A reconnect cannot leave stale sockets or duplicate subscriptions.

### WS-C: Play experience

Owner: frontend/play
Primary paths: `web-next/src/features/play`,
`web-next/src/components/board`

Deliverables:

- New board renderer and interaction model.
- Game lifecycle state machine and server snapshot reducer.
- New-game, move, undo, resign, PGN, and promotion flows.
- Demo engine with color-correct behavior.
- Responsive play layout and accessible board controls.

Exit gate:

- All play flows pass browser tests on mobile and desktop.
- Server terminal status is never re-derived from a bare FEN.
- The human cannot move the opponent's pieces in live or demo mode.

### WS-D: Watch experience

Owner: frontend/watch
Primary paths: `web-next/src/features/watch`,
`web-next/src/components/charts`

Deliverables:

- Lobby and live-game views.
- Metrics, checkpoint, arena, and journal panels.
- Run-scoped event reduction and bounded rendering.
- Connection, stale, empty, and error presentations.
- Responsive dashboard layout.

Exit gate:

- A trainer restart cannot leave old games rendered as live.
- Replayed journal lines do not duplicate.
- Long sessions remain bounded in DOM and memory.

### WS-E: Content and quality

Owner: frontend/content + QA
Primary paths: `web-next/src/features/home`,
`web-next/src/features/about`, `web-next/tests`, `web-next/e2e`

Deliverables:

- New Home and About content.
- Unit, contract, browser, visual, and accessibility coverage.
- Screenshot matrix and console/network failure capture.
- Bundle and runtime performance budgets.

Exit gate:

- All routes pass the browser matrix.
- No console errors, failed requests, or horizontal overflow.
- Accessibility checks pass for the agreed scope.

### WS-F: Cutover and legacy removal

Owner: frontend/platform
Primary paths: `web/`, `web-react/`, `web-next/`, CI, server docs

Deliverables:

- Delete both old clients.
- Promote `web-next/` to `web/`.
- Update CI and deployment documentation.
- Verify the server serves only the new canonical artifact.
- Record the rollback point and post-cutover checks.

Exit gate:

- No old frontend files or references remain.
- The production artifact passes the full browser suite.
- Reverting the cutover PR restores the previous frontend.

## 11. Delivery sequence

The sequence is designed so every merged PR leaves the current production site
working. `web-next/` is additive until the final cutover.

### PR 1 — design direction and isolated scaffold

Scope:

- Create `web-next/` with React, Vite, TypeScript, Motion, Radix, Vitest,
  React Testing Library, and Playwright.
- Add the app shell, router, design tokens, theme primitives, and CI job.
- Produce two or three high-fidelity visual directions for owner selection.
- Include desktop and mobile compositions and a motion sample in each direction.
- Enforce the no-import boundary with a lint rule or CI check.

Exit criteria:

- The new app builds independently.
- The old app is untouched and still builds.
- The owner has selected a visual direction.
- No feature code has been copied from either old client.

### PR 2 — protocol, schemas, and state foundation

Scope:

- REST client, error model, WS state machine, subscription registry, and schemas.
- Session, settings, play, and watch stores.
- Unit tests for protocol and state transitions.

Exit criteria:

- Reconnect, stale detection, token handling, and run-scoped reduction are tested.
- No browser is required for protocol tests.
- No token appears in persistent storage or logs.

### PR 3 — Play vertical slice

Scope:

- Board, pieces, coordinates, promotion, move list, game controls, and Play page.
- Live and demo modes.
- Mobile and desktop layouts.

Exit criteria:

- New game, move, undo, resign, flip, promotion, PGN, and game-over flows pass.
- White, black, and random starts behave correctly.
- Server-finished states are rendered from server data.

### PR 4 — Watch vertical slice

Scope:

- Lobby, live games, metrics, checkpoints, arena, journal, and Watch page.
- Run-scoped event reduction and bounded rendering.
- Connection and empty states.

Exit criteria:

- Live and replayed events render correctly.
- A simulated trainer restart does not leave stale live games.
- Journal backlog deduplicates and remains bounded.

### PR 5 — Home, About, accessibility, and visual completion

Scope:

- New Home and About pages.
- Final responsive navigation and content.
- Accessibility pass, reduced motion, theme completion, and visual polish.
- Full screenshot matrix.

Exit criteria:

- Every route passes the agreed browser matrix.
- No horizontal overflow, console errors, or failed requests.
- Keyboard and touch flows are usable.

### PR 6 — cutover and destruction

Scope:

- Delete `web/` and `web-react/`.
- Move `web-next/` to `web/`.
- Update CI, server-facing docs, README, and build verification.
- Run the full browser suite against the production artifact.

Exit criteria:

- The final tree contains one frontend.
- The server serves the new build and rejects stale artifacts.
- The cutover PR is the single rollback point.

## 12. Quality gates

### 12.1 Static gates

- TypeScript type checks pass.
- Unit tests pass.
- Production build succeeds.
- Lint/format checks pass for the new workspace.
- `git diff --check` is clean.
- No import crosses from `web-next/` into either legacy client.

### 12.2 Contract gates

- REST success and error payloads are validated.
- WS messages are validated before entering state.
- Capability tokens are never persisted or logged.
- Game snapshots, not bare FENs, determine live terminal state.
- Run IDs scope live and game-end events.
- Reconnect resubscribes every active topic exactly once.

### 12.3 Browser gates

- Routes load by direct navigation and hard refresh.
- Play works with white, black, and random starts.
- Move, illegal move, promotion, undo, resign, and PGN flows pass.
- Offline demo mode works and respects the human's color.
- Watch handles live frames, backlog, reconnect, and trainer restart.
- No console errors or failed network requests.
- No horizontal overflow at the agreed viewport matrix.

### 12.4 Accessibility gates

- All interactive controls have accessible names.
- Keyboard-only play is possible.
- Focus is visible and restored correctly after dialogs.
- Touch targets meet the agreed minimum size.
- Reduced motion is honored.
- Contrast meets WCAG AA for text and essential controls.

### 12.5 Visual excellence gates

- The selected art direction is visibly implemented, not approximated with
  default component styles.
- Typography, spacing, color, and board treatment match the approved direction.
- Motion is smooth, consistent, and interruptible; it never blocks input.
- Hover, press, focus, drag, loading, empty, error, and success states are all
  designed.
- Desktop and mobile screenshots look intentionally composed.
- Light and dark themes both meet the same visual bar.
- Reduced-motion mode preserves the design quality.
- The owner approves the final screenshot and motion review.

### 12.6 Performance gates

- Initial JavaScript and CSS stay within the agreed budgets.
- Route chunks load on demand.
- Journal and live-game collections have explicit bounds.
- Board interaction does not trigger unrelated dashboard rerenders.
- Animation stays smooth without layout thrash.
- No unbounded timers, subscriptions, object URLs, or event listeners survive
  route teardown.

## 13. Risk register

| Risk | Impact | Mitigation |
|---|---|---|
| Visual direction is subjective | Rework late in the project | Approve high-fidelity directions and motion samples before feature implementation |
| UI looks like a generic template | Fails the product goal | Custom art direction, primitive gallery, and owner visual gate |
| Hidden behavior in the old client is missed | Feature regression | Build a contract inventory and parity checklist before deletion |
| WebSocket reconnect regressions | Stale or duplicated live state | Model connection state explicitly and test it without a browser |
| Capability token leakage | Unauthorized game access | Memory-only tokens, schema validation, log redaction, security review |
| Mobile board gestures conflict with scrolling | Poor phone play | Use explicit touch-action rules and test on real mobile viewports |
| Demo and live modes diverge | Confusing behavior | Share one game-state interface and test both modes against it |
| Watch rendering grows without bound | Slow long sessions | Cap collections and virtualize or window large lists |
| CI browser tests become flaky | Slow delivery | Use deterministic fixtures, isolated state, and trace-on-retry |
| Cutover serves a stale artifact | Production outage or old UI | Verify manifest/mount contract and test the built artifact |
| Scope expands into new features | Rebuild never finishes | Defer new surfaces until parity is merged |
| Old React code is forgotten | Continued ambiguity | Delete it in the cutover and check for references |
| Local runtime verification is unavailable | Delayed visual feedback | Use CI screenshots/traces and schedule a dedicated browser window |

## 14. Rollback and containment

Before cutover:

- Every PR is additive under `web-next/`.
- The old site remains the production artifact.
- Reverting any additive PR does not affect the old site.

At cutover:

- The cutover PR contains the deletion, rename, CI changes, and docs updates.
- The previous frontend remains in git history and in the pre-cutover `main`.
- If the new artifact fails, revert the cutover PR and redeploy the previous
  build.
- Do not hot-patch the old frontend back into the tree unless the revert itself
  is insufficient.

After cutover:

- Keep the rollback point documented until the new app has completed a stable
  observation window.
- Any backend contract defect discovered by the new client gets a separate
  backend PR; do not hide it with a permanent compatibility shim.

## 15. Definition of done

The rebuild is complete when all of the following are true:

- `web-react/` does not exist.
- `web-next/` does not exist.
- `web/` contains only the new application.
- No source file imports or references either legacy client.
- No old theme names, mock assets, or obsolete frontend docs remain.
- The server serves the new production build and rejects stale artifacts.
- All static, contract, browser, accessibility, visual, and performance gates
  pass.
- Play and Watch satisfy the parity checklist.
- The owner has approved the final visual direction, screenshot matrix, and
  motion review.
- The interface meets the visual excellence bar in both themes and at mobile
  and desktop sizes.
- The rollback point is documented.
- The maintenance automation remains paused until the owner chooses to resume
  it.

## 16. Immediate next actions

1. Approve the sleek visual direction and select one of the high-fidelity
   concepts.
2. Create the React `web-next/` scaffold and CI isolation.
3. Build the primitive gallery and motion sample before feature code.
4. Write the contract inventory and parity checklist.
5. Begin the protocol/state foundation after the design direction is selected.