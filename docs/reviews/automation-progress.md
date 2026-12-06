# Automation progress

Rolling report of the **last 5** continuous review cycles. Older reports are
moved to `automation-progress-archive.md`. Every entry is timestamped in local
ISO-8601 (America/Chicago, UTC offset included) and UTC.

## Last 5 reports (index)

| Cycle | Started (CT) | Finished (CT) | Status | PRs | Next action |
|---|---|---|---|---|---|
| 2 | 2026-12-05T21:07:05-06:00 | in progress | Frontend fixes in progress | pending | Svelte PR, then React/ops/Rust |
| 1 | 2026-12-05T20:47:46-06:00 | 2026-12-05T20:57:00-06:00 | Merged; `main` CI green | #250, #251 | Frontend review fixes, then ops/Rust |

---

## Cycle 2 — 2026-12-05T21:07:05-06:00 / 2026-12-06T03:07:05Z

- **[2026-12-05T21:07:05-06:00 / 2026-12-06T03:07:05Z] START (elapsed 0s).**
  No open PRs. Synced `automation/review-loop` to `origin/main` (`f02660c`).
  Scope: frontend review tickets from the 2026-12-05 post-merge review.
- **[2026-12-05T21:08:00-06:00 / 2026-12-06T03:08:00Z] REVIEW (elapsed ~55s).**
  Confirmed Svelte findings: live slots survive disconnect and render as live;
  reconnect resets some evidence but leaves `sawRunFrame`/gate clocks, allowing
  false gate inference; `game_end` without a run id can pollute the current
  run's ticker; journal backlog replays duplicate lines; `noteLogFrame` checks
  `replayed` on the parsed inner JSON instead of the outer payload; undo and
  resign do not hold an in-flight guard; `getState`/`gamePgn` omit the
  capability token; starting a new live game orphans the previous one; all four
  views nest `<main>` inside `App.svelte`'s `<main>`. React has the same
  token/undo issues plus game-number-only live slot keys and timestamp-based
  journal dedupe.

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