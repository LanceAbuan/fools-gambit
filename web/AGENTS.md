# web agent rules

## Product and design

- Swiss is the lead design language: strict grid, precise typography, hairline
  rules, 2px corners, mono labels, and disciplined negative space.
- Light and dark are first-class themes. Dark uses Obsidian surfaces but keeps
  the same Swiss composition.
- Cobalt is the primary accent. Lime is reserved for live/positive status in
  dark mode; never use it decoratively.
- No gradients, glassmorphism, generic admin templates, or prebuilt themes.
- Use the existing tokens and UI primitives. Do not invent one-off colors,
  shadows, or animation curves.

## Data and security

- Use the real FastAPI REST and WebSocket contracts. Never fabricate production
  metrics, games, logs, or checkpoints.
- The server is authoritative for live game state.
- Play tokens stay in memory. Never persist, log, or place them in URLs.
- Scope live and game-end events by `run_id`.
- Bound journals, live games, and finishes.
- Show honest loading, empty, offline, and error states.

## Code boundaries

- This is the canonical client. Do not import from or recreate the deleted
  legacy Svelte/React clients.
- Keep feature code in its feature folder and shared primitives in
  `components/ui`.
- Use the existing stores and API clients; do not create parallel protocol
  implementations.
- Keep components focused and files reviewable.
- No screenshots, browser automation, dev servers, or builds unless the owner
  explicitly authorizes a verification window.

## Verification

- Add unit tests for state/protocol behavior and Playwright coverage for user
  flows.
- Run `npm run typecheck`, `npm test`, and `npm run build` only when authorized.
- CI is the runtime gate while local execution is restricted.
- Report files changed, behavior added, and any assumptions.