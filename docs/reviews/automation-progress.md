# Automation progress

Rolling report of the **last 5** continuous review cycles. Older reports are
moved to `automation-progress-archive.md`. Every entry is timestamped in local
ISO-8601 (America/Chicago, UTC offset included) and UTC.

## Last 5 reports (index)

| Cycle | Started (CT) | Finished (CT) | Status | PRs | Next action |
|---|---|---|---|---|---|
| 3 | 2026-12-05T21:29:52-06:00 | 2026-12-05T21:38:05-06:00 | Merged; `main` CI green | #255 | Ops/CI, then Rust |
| 2 | 2026-12-05T21:07:05-06:00 | 2026-12-05T21:22:01-06:00 | Merged; `main` CI green | #253 | React parity, then ops/Rust |
| 1 | 2026-12-05T20:47:46-06:00 | 2026-12-05T20:57:00-06:00 | Merged; `main` CI green | #250, #251 | Frontend review fixes, then ops/Rust |

---

## Cycle 3 — 2026-12-05T21:29:52-06:00 / 2026-12-06T03:29:52Z

- **[2026-12-05T21:29:52-06:00 / 2026-12-06T03:29:52Z] START (elapsed 0s).**
  No open PRs. Synced to `origin/main` (`93e84c7`). Scope: React legacy
  parity with the Svelte auth/state/a11y fixes.
- **[2026-12-05T21:30:30-06:00 / 2026-12-06T03:30:30Z] REVIEW (elapsed ~38s).**
  Confirmed the legacy React client had the same token-less `getState`/
  `gamePgn` calls, no orphaned-game cleanup, no undo/resign in-flight guards,
  game-number-only live-slot keys, timestamp/prefix-based journal dedupe that
  fails across reconnects, and stale boards after disconnect.
- **[2026-12-05T21:34:00-06:00 / 2026-12-06T03:34:00Z] IMPLEMENTATION
  (elapsed ~4m08s).** Pushed `2246871` on `fix/react-parity`: token-aware
  state/PGN, durable-replacement cleanup, undo/resign guards, run-scoped
  `LiveSlot.key` and `game_end`, disconnect clearing, and content-based
  journal dedupe. Static check: `git diff --check` clean. CI is the runtime
  gate.
- **[2026-12-05T21:36:30-06:00 / 2026-12-06T03:36:30Z] CI (elapsed
  ~6m38s).** PR #255 run `47603853297`: Python, Rust, and Web checks all
  passed.
- **[2026-12-05T21:37:00-06:00 / 2026-12-06T03:37:00Z] MERGE (elapsed
  ~7m08s).** Merged #255 as `c50152b` into `main`.
- **[2026-12-05T21:37:40-06:00 / 2026-12-06T03:37:40Z] MAIN CI (elapsed
  ~7m48s).** Run `47604076350` completed successfully: Python tests/Ruff,
  Rust tests/clippy, and Svelte type-check/build all green.
- **[2026-12-05T21:38:05-06:00 / 2026-12-06T03:38:05Z] TODO + REPORT
  (elapsed ~8m13s).** Marked React parity complete in `docs/TODO.md`; ops/CI,
  Rust, and MEAS-001 remain open.
- **Files changed:** `web-react/src/lib/api/http.ts`,
  `web-react/src/lib/hooks/useWatchFeed.ts`,
  `web-react/src/lib/state/game.ts`, `web-react/src/pages/Watch.tsx`,
  `docs/TODO.md`, `docs/reviews/automation-progress.md`.
- **PR:** [#255](https://github.com/LanceAbuan/fools-gambit/pull/255).
- **Merge commit:** `c50152b14f337d4e7f855e082657d9e4a8ca0875`.
- **Main CI:** run `47604076350` — success.
- **Blockers:** none.
- **Next action:** ops/CI review tickets (`.github/workflows/ci.yml`,
  `scripts/watchdog.ps1`, `scripts/backup_run.ps1`), then Rust core.

---

## Cycle 2 — 2026-12-05T21:07:05-06:00 / 2026-12-06T03:07:05Z

- **[2026-12-05T21:07:05-06:00 / 2026-12-06T03:07:05Z] START (elapsed 0s).**
  No open PRs. Synced the automation worktree to `origin/main` (`f02660c`).
  Scope: Svelte frontend review tickets.
- **[2026-12-05T21:08:00-06:00 / 2026-12-06T03:08:00Z] REVIEW (elapsed ~55s).**
  Confirmed: live slots survived disconnect and rendered as live; reconnect
  reset some evidence but left `sawRunFrame`/gate clocks, allowing false gate
  inference; unscoped `game_end` frames could pollute the current run's
  ticker; journal backlog replays duplicated lines; `noteLogFrame` checked
  `replayed` on the parsed inner JSON instead of the outer payload; undo and
  resign had no in-flight guard; `getState`/`gamePgn` omitted the capability
  token; replacing a live game orphaned the old one; all four views nested
  `<main>` inside `App.svelte`'s `<main>`.
- **[2026-12-05T21:16:00-06:00 / 2026-12-06T03:16:00Z] IMPLEMENTATION
  (elapsed ~8m55s).** Pushed `0a44b67` on `fix/frontend-review`: run-scoped
  live state and finishes, honest reconnect evidence, content-based journal
  dedupe, outer replay-marker handling, token-aware state/PGN, orphan cleanup,
  undo/resign guards, nested-main removal, and nav/theme/board/journal a11y.
  Static checks: `git diff --check` clean. CI is the runtime gate.
- **[2026-12-05T21:19:30-06:00 / 2026-12-06T03:19:30Z] CI (elapsed
  ~12m25s).** PR #253 run `47602379471`: Python, Rust, and Web checks all
  passed (Svelte type-check/build included).
- **[2026-12-05T21:20:30-06:00 / 2026-12-06T03:20:30Z] MERGE (elapsed
  ~13m25s).** Merged #253 as `aa54262` into `main`.
- **[2026-12-05T21:21:30-06:00 / 2026-12-06T03:21:30Z] MAIN CI (elapsed
  ~14m25s).** Run `47602604940` completed successfully: Python tests/Ruff,
  Rust tests/clippy, and Svelte type-check/build all green.
- **[2026-12-05T21:22:01-06:00 / 2026-12-06T03:22:01Z] TODO + REPORT
  (elapsed ~14m56s).** Marked the Svelte ticket complete in `docs/TODO.md`;
  split React parity into its own ticket; ops/Rust and MEAS-001 remain open.
- **Files changed:** `web/src/App.svelte`, `web/src/lib/api/http.ts`,
  `web/src/lib/components/Board.svelte`,
  `web/src/lib/components/ThemeSwitcher.svelte`,
  `web/src/lib/game.svelte.ts`, `web/src/views/AboutView.svelte`,
  `web/src/views/HomeView.svelte`, `web/src/views/PlayView.svelte`,
  `web/src/views/WatchView.svelte`, `docs/TODO.md`,
  `docs/reviews/automation-progress.md`.
- **PR:** [#253](https://github.com/LanceAbuan/fools-gambit/pull/253).
- **Merge commit:** `aa54262baa01ed27e52a60261865710312af3a76`.
- **Main CI:** run `47602604940` — success.
- **Blockers:** none.
- **Next action:** React legacy parity (`web-react/`), then ops/CI and Rust
  review tickets.

---

## Cycle 1 — 2026-12-05T20:47:46-06:00 / 2026-12-06T02:47:46Z

- **[2026-12-05T20:47:46-06:00 / 2026-12-06T02:47:46Z] START (elapsed 0s).**
  Created dedicated worktree `D:\github repos\fools-gambit-auto` on
  `automation/review-loop` from `origin/main`. Scope: open PR health first,
  then review/TODO maintenance. No project code, tests, builds, servers, or
  training were run locally; CI is the runtime gate.
- **[2026-12-05T20:48:30-06:00 / 2026-12-06T02:48:30Z] REVIEW (elapsed ~44s).**
  PR #250 (training) had 6 Python failures: `Ladder.match` passed the new
  `sequential=` keyword to overridable `Arena.run` implementations, breaking
  `_ScriptedArena` and other test doubles. PR #251 (backend) had 1 Python
  failure: the journal regression test assumed the replayed backlog contained
  only the pending line, but the seed line is also in the window.
- **[2026-12-05T20:50:10-06:00 / 2026-12-06T02:50:10Z] IMPLEMENTATION
  (elapsed ~2m24s).** Pushed `f1f4a1e` to `fix/review-training`: `match` now
  scopes `_force_sequential` around the existing `run(candidate, champion)`
  call, preserving override signatures while keeping SPRT ordering. Pushed
  `a378a06` to `fix/review-backend`: the test now searches the replayed
  backlog for the pending line instead of assuming position. Ruff and
  `git diff --check` passed for both branches.
- **[2026-12-05T20:52:20-06:00 / 2026-12-06T02:52:20Z] CI (elapsed ~4m34s).**
  PR #250 run `47600276999`: Python, Rust, and Web all passed. PR #251 run
  `47600315126`: Python, Rust, and Web all passed.
- **[2026-12-05T20:54:12-06:00 / 2026-12-06T02:54:12Z] MERGE (elapsed
  ~6m26s).** Merged #250 as `c6486df` and #251 as `5e4ee11` into `main`.
- **[2026-12-05T20:56:31-06:00 / 2026-12-06T02:56:31Z] MAIN CI (elapsed
  ~8m45s).** Run `47600554340` completed successfully: Python 3.13 tests,
  Ruff, Rust tests/clippy, and the Svelte build all green.
- **[2026-12-05T20:57:00-06:00 / 2026-12-06T02:57:00Z] TODO + REPORT
  (elapsed ~9m14s).** Added the automation section to `docs/TODO.md` with the
  two completed CI tickets and the remaining frontend, ops, Rust, and MEAS-001
  tickets. This report is the first entry in the rolling last-5 window.
- **Files changed:** `training/ladder.py`,
  `tests/test_ws_journal.py`, `docs/TODO.md`,
  `docs/reviews/automation-progress.md`.
- **PRs:** [#250](https://github.com/LanceAbuan/fools-gambit/pull/250),
  [#251](https://github.com/LanceAbuan/fools-gambit/pull/251).
- **Merge commits:** `c6486dfefff78ece49f0d53f31828192af8800c9`,
  `5e4ee111957ecc2fe4b6ed62cfea2e1f2101b641`.
- **Main CI:** run `47600554340` — success at 2026-12-06T02:56:31Z.
- **Blockers:** none for this cycle.
- **Next action:** implement the frontend review fixes (run-scoped/disconnect
  state, reconnect evidence, orphaned games, undo/resign in-flight guards,
  nested `<main>`, journal dedupe, token-aware state/PGN, accessibility, React
  parity), then ops/CI and Rust review tickets.