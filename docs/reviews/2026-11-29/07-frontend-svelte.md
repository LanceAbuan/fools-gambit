# Frontend review — Svelte 5 client (`web/src`) + the API contract it consumes

Branch: `fix/eval-scorer-name-shadowing` · Read-only review · No repo files modified.
Reviewer lens: Svelte 5 runes correctness, WS lifecycle, races, formatting, a11y at 390 px / 1440 px.

**Headline question answered up front: yes — the stale React bundle in `web/dist` is what is
currently served.** I confirmed it against the live server (one read-only `GET /`):
`HTTP 200` with `<div id="root">`, loading `/assets/index-CjOiGXVu.js` (618 989 B, React
signatures, zero Svelte markers). The real Svelte build sits in the gitignored
`web/dist-svelte-backup/` (`/assets/index-CuykXLHf.js`, 170 062 B, Svelte markers, `<div id="app">`).
Every Svelte change reviewed below is currently invisible on the deployed origin.

---

## BLOCKER

### 1. The deploy path serves a foreign (React) bundle; the Svelte build is never published

**Files:** `server/main.py:85` · `.github/workflows/ci.yml:31` · `web/dist/index.html:13` · `web/index.html:16`

**Evidence**
```py
# server/main.py:85
if config.WEB_DIST.is_dir():
```
```yaml
# .github/workflows/ci.yml:31  (last web step — no upload-artifact, no deploy job)
- name: Build
  run: npm run build
```
```html
<!-- web/dist/index.html:13   (served today) -->
<div id="root"></div>
<!-- web/index.html:16        (what Vite actually builds from) -->
<div id="app"></div>
```

**User-visible symptom.** Hard-navigating to `/watch` on the deployed origin (single-origin
`8000`, `config.WEB_DIST` defaults to `<repo>/web/dist`) returns the old React SPA. The live
"watch training" page, the live-games wall, the keyboard board and every FS-6/FS-8 fix do not
exist for users; only `vite dev` on :5173 shows them. Because `web/dist/` is gitignored
(`.gitignore:29`), a clean clone serves **no** SPA at all, and CI's build output dies inside the
runner. The repo's own `docs/TODO.md:324-327` already tracks this as open item #8 ("Deploy
truth") — it is not a stale note, it is unfixed.

**Fix.** Make the build part of the serving path, not a side effect: (a) add `cd web && npm ci &&
npm run build` to the deploy/run script (or a `prestart` step) so `web/dist` is always newer
than `web/src`; (b) in CI, `actions/upload-artifact` the `web/dist` tree and deploy that artifact;
(c) harden `create_app()` to refuse a bundle it did not build — e.g. check
`(WEB_DIST/"index.html")` contains `id="app"` and log a loud error otherwise, instead of silently
mounting whatever `#root` app is lying there. Delete `web/dist` and `web/dist-svelte-backup`
before the first rebuilt deploy so there is exactly one client.

**CONFIDENT** (verified by live GET + bundle inspection + gitignore/CI read).

---

## HIGH

### 2. Self-invalidating `$effect` restarts its own 1 s ticker, so the finishes ticker and the gate clock freeze

**File:** `web/src/views/WatchView.svelte:420-429`

**Evidence**
```js
$effect(() => {
  if (recentEnds.length === 0 && !sawRunFrame) return;   // ← reads $state
  const t = setInterval(() => {
    nowTick = Date.now();
    if (recentEnds.some((e) => nowTick - e.at >= FINISHES_TTL_MS)) {
      recentEnds = recentEnds.filter((e) => nowTick - e.at < FINISHES_TTL_MS); // ← writes the same $state
    }
  }, 1000);
  return () => clearInterval(t);
});
```

**User-visible symptom.** The effect reads `recentEnds`/`sawRunFrame` and the interval writes
`recentEnds`; every `pushFinish()` reassignment (`:391`) and every prune invalidates the effect,
so the 1 s interval is torn down and re-created before it can fire. During self-play the wall
streams up to 16 boards and games end roughly once a second, so `nowTick` stops advancing:
`relAge()` sticks on "just now", the `expiring` fade never starts, rows pass their 3-minute TTL
and are never pruned (pruning lives only inside the dead tick), and the gate-quiet inference
(`panelMode`, `:479-485`) plus `journalAgeTxt` freeze on a stale `nowTick`. The panel silently
lies about freshness — the one thing this page is built to be honest about.

**Fix.** Start the ticker once and keep the body non-reactive:
```js
$effect(() => {
  const t = setInterval(() => {
    nowTick = Date.now();
    untrack(() => {
      if (recentEnds.some((e) => nowTick - e.at >= FINISHES_TTL_MS))
        recentEnds = recentEnds.filter((e) => nowTick - e.at < FINISHES_TTL_MS);
    });
  }, 1000);
  return () => clearInterval(t);
});
```
(the `recentEnds.length === 0 && !sawRunFrame` early-exit can move inside the tick body, or be
replaced by an `$effect` that only arms/disarms a boolean).

**CONFIDENT** on the mechanism (effect re-created per write); the visible stall is expected
whenever finish rate ≥ 1/s, which is the normal training shape.

### 3. Board exposes ~96 inert `role="button"` elements to assistive tech, and the keyboard cursor is never announced

**File:** `web/src/lib/components/Board.svelte:498-508`, `:548-560`, `:527-530`

**Evidence**
```svelte
<rect … class={isDark(sq) ? 'dark' : 'light'}
  role={active ? 'button' : undefined}
  aria-label={`square ${sq}`}
  onpointerdown={(e) => onSquareDown(sq, e)} />
```
```svelte
<g class="piece" … role={active ? 'button' : undefined}
   aria-label={`${p.color === 'w' ? 'white' : 'black'} ${pieceName(p.type)} on ${p.square}`}
   onpointerdown={(e) => onPieceDown(p, e)} …>
```

**User-visible symptom.** The wrapper is `role="application"` with a correct instruction
label, but every square *and* every piece inside it is also announced as a button — with no
`tabindex`, no key handlers, no `aria-pressed`. Activating "square e4 / white pawn on e2" with
Enter or a double-tap does nothing, so a screen-reader user is offered 96 dead controls and
cannot play. Worse, moving the keyboard cursor (`kcursor`, `:527`) and selecting a piece change
only pixels: there is no `aria-live` region and no `aria-label` update, so a keyboard + AT user
gets zero feedback about where the cursor is or what is selected. Sighted keyboard users are fine
(visible dashed gold cursor, `:focus-visible` outline at `:723`); this is an AT-only blocker, but
the repo's own FS-8 a11y contract claims the roving-cursor pattern works.

**Fix.** Pick one model and make it truthful: drop `role`/`aria-label` from the squares and
pieces (the wrapper owns the semantics), and add a visually-hidden `aria-live="polite"` line that
announces cursor/selection/move ("cursor e4, white pawn", "e4 selected, e5 legal", "knight f3,
check"). If the squares are meant to be individually operable, give the *cursor* the single
roving `tabindex` and a real `keydown` handler rather than 64 unoperable buttons.

**CONFIDENT** (structural; the `role` is dynamic, which is why `svelte-check` never warned).

---

## MEDIUM

### 4. A transient `/api/games` failure wipes a real arena ledger and demotes the chart to "sample"

**File:** `web/src/views/WatchView.svelte:607-614`, `:656-677`, `:771-774`

**Evidence**
```js
async function refreshArena(): Promise<void> {
  try { const r = await fetchGames('arena'); arena = r.games; }
  catch { arena = null; // endpoint absent/unreachable — the fallback copy stays honest
  }
}
```
`refreshArena()` re-fires every time the metrics `arena_games` counter moves (`:771-774`), i.e.
right after a title match — the busiest moment for the DB.

**User-visible symptom.** One dropped request replaces a correctly rendered ledger with
"Arena ledger not available yet", and because `chartData` falls through to
`{ real: false }`, the real Elo curve is swapped for the dashed SAMPLE curve and the caption
flips to "REAL PLOTS APPEAR AFTER THE FIRST ARENA MATCH" — on a site that has arena matches. The
honesty layer reports the opposite of the truth, then re-corrects on the next 10 s metrics tick.

**Fix.** Distinguish "never loaded" from "refresh failed": keep the last good value
(`arena ??= r.games` on success, and on error keep `arena` and set a separate
`arenaStale = true` that renders a quiet "could not refresh (showing last known)" note). Only
`arena === null && !arenaLoadedOnce` may show the "not available" empty state.

**CONFIDENT.**

### 5. Picking "The Fool (trained)" on any 4xx/5xx silently drops the player into a demo game

**Files:** `web/src/lib/game.svelte.ts:173-179` · `web/src/views/PlayView.svelte:194-195`

**Evidence**
```ts
} catch (err) {
  this.backendUp = err instanceof api.ApiError;
  this.mode = 'demo';
  this.gameId = null;
  this.newGame(color);
  this.setNotice(err instanceof api.ApiError ? `BACKEND ERROR · ${err.message}` : 'OFFLINE · DEMO MODE');
}
```
```svelte
<option value="nn" disabled={!nnReady}>   <!-- nnReady = bestKnownElo(metrics) !== null -->
```

**User-visible symptom.** `nnReady` is inferred from a metrics file; `POST /play/new` answers
503 "no trained model yet" when the champion checkpoint is missing/renamed/locked, or 429 from
the shared token bucket (`docs/TODO.md` #6). In all three cases the player who chose the *trained*
bot is quietly put in a **local demo** game against the built-in bot — wrong opponent, no
server-side game, and the 4 s notice (`setNotice`, `:218-230`) is the only clue before it vanishes.
`beginJourney` returns normally, so the UI reports success.

**Fix.** On `ApiError`, do not teleport the user into demo: leave `mode` untouched, surface a
persistent inline error next to the opponent card ("couldn't start the trained game — retrying
available"), keep the button enabled for a retry, and reserve the demo fallback for
`NetworkError` only (unreachable backend, where demo is the honest answer).

**CONFIDENT** on behaviour; **SUSPECTED** that a prod 503 is reachable today (depends on whether
a champion checkpoint is always present — the client cannot know, which is the point).

---

## LOW

### 6. Inconsistent Elo grouping and a unit-guessing win rate

**File:** `web/src/views/WatchView.svelte:812-816`, `:997`, `:1216`, `:1248`

**Evidence**
```js
const winRateText = $derived(liveMetrics?.win_rate != null
  ? `${((liveMetrics.win_rate <= 1 ? liveMetrics.win_rate * 100 : liveMetrics.win_rate)).toFixed(1)}%`
  : '54.7%');
```
```svelte
<strong>{eloText}</strong>                                  <!-- "1,625"  (toLocaleString en-US) -->
… the run's last word was iteration {lastIter.n} · elo {Math.round(lastIter.elo)}  <!-- "1625" -->
… <span class="lb-elo">{Math.round(row.elo).toLocaleString('en-US')}</span>        <!-- "1,650" -->
… typeof a.elo === 'number' ? `elo ${Math.round(a.elo)}` : 'elo none'              <!-- "elo 1650" -->
```

**User-visible symptom.** Right next to each other at 1440 px the progress panel says
**1,625** and the gate line / arena rows say **1625** / **elo 1650** — reads like a different
statistic. The `win_rate <= 1` heuristic also misfires on the boundary: a server that reports a
percentage (`1` = 1 %) renders "100.0 %".

**Fix.** One formatter, used everywhere: `const fmtElo = (v: number) => Math.round(v).toLocaleString('en-US')`
and apply it at `:997`, `:1216`, `:1248`. For the win rate, pin the unit in the contract
(`win_rate` is 0..1 fraction — `http.ts:44` should say so) and drop the guess, or render
`(v * 100).toFixed(1)` only after `v <= 1 && v >= 0` validation that also rejects the ambiguous
`1` case with a "—".

**CONFIDENT.**

---

## Verified clean (checked, no finding)

- **WS lifecycle / reconnect.** `web/src/lib/api/ws.ts` has one reconnect owner (`handleClose`),
  idempotent close via `closedSockets`, exponential backoff capped at 15 s with `attempt = 0` on
  open, resubscribe of every topic on open, and full listener removal in `stop()/destroy()`. The
  half-open guard (`FORCE_CLOSE_GRACE_MS`) correctly re-enters the same close path. Server side
  (`server/ws.py:120-130`) makes a duplicate `subscribe` a no-op, so a re-mount cannot leak a
  second pump.
- **No duplicate subscriptions on Watch re-mount.** The `$effect` at `WatchView.svelte:786-807`
  registers handlers *before* `socket.start()`, and its cleanup unsubscribes handlers, clears
  `endTimers` and stops the socket; the effect has no reactive reads, so it runs exactly once per
  mount.
- **Watchdog cannot false-loop.** `TRAIN_STALE_MS = 25 s` vs `server/telemetry.py:50`
  (`INTERVAL_SECONDS = 10.0`, pushed regardless of training activity, plus a subscribe-time
  snapshot at `ws.py:307`) — verified the page does not thrash when training is paused.
- **"New game mid-animation" race.** `applySnapshot` rejects superseded snapshots by `game_id`
  (`game.svelte.ts:247`), and `Board`'s glide guard cancels the previous rAF, requires an exact
  single-ply `lastMove` match and snaps on flips/drags/coalesced frames
  (`Board.svelte:158-215`) — no cross-game piece teleport found.
- **`$effect` writes.** All other effects that write state are `$effect.pre` over `untrack`ed
  reads (`Board.svelte:196-233`) or write DOM scroll positions only
  (`WatchView.svelte:143-146`, `:503-506`); no derived value with a side effect.
- **Loading / empty / error states.** Every panel (live games, journal, leaderboard, arena,
  progress) has a distinct empty state, and the three-state live panel ('live' / 'gate' / 'empty')
  is derived, not asserted from stale frames. `Tip.svelte` is a real `<button>` with
  `aria-describedby`, `aria-expanded`, Escape handling and viewport-clamped positioning.
- **390 px layout.** `app.css:1688-1754` wraps the topbar, stacks `.play-grid`/`.watch-grid` and
  wraps `.board-controls`; `.live-grid` drops to 2 columns at ≤560 px with `minmax(0, 1fr)`
  tracks, and finishes/arena rows wrap instead of pushing the page sideways.
