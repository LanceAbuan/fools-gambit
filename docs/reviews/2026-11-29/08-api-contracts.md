# 08 — API / contract review (FastAPI ↔ WebSocket ↔ SQLite ↔ Svelte)

**Tree reviewed:** `D:\github repos\TheFoolsGambitPython`, HEAD `1f821aa` (branch `chore/ruff-zero`; the eval-scorer fix `04a4361` is in this history). Requested branch `fix/eval-scorer-name-shadowing` does not exist in this clone — reviewed the tree as found. Read-only: nothing in the repo was modified, no services touched, no tests run.

**Scope:** producer/consumer pairs across `server/api/*.py`, `server/main.py`, `server/ws.py`, `server/telemetry.py`, `server/journal.py`, `server/db.py`, `web/src/lib/api/*.ts`, `web/src/**/*.svelte`, `docs/*.md`, `README.md`.

**Answer up front — "does the watch-training-live path survive a trainer restart?"**
Partly. The *file-backed* half survives (metrics file + rotation-aware journal tail + subscribe-time `seek_to_now`), but the *live-board* half does not: game ids repeat on a new run and nothing on the wire scopes a frame to a run, so a browser that stayed connected through a trainer restart merges the old run's state into the new run's cells (finding 1). The watch topic also has no schema version and no typed contract for iteration/loss/eval/gate facts (finding 4).

---

## 1. [HIGH] Live-board slots are not run-scoped: a trainer restart reuses game ids and the client cannot tell

**Producer / transport**
- `training/pipeline.py:858` — `game_offset=iteration * profile.games_per_iteration,` (ids are only unique *within* a run; a fresh run restarts at iteration 0 → ids 0..N again).
- `training/selfplay.py:872` — `return GameStream(self.journal, self.run_id, self.regime, self.game_offset + game_index)`
- `training/selfplay.py:840-849` — the writer *does* put `run_id` on the end event:
  ```python
  "kind": "game_end",
  "run_id": self.run_id,
  ```
- `server/journal.py:169-176` — the server drops it:
  ```python
  return (
      GAME_END_FRAME,
      {"game": _as_int(game), "result": ..., "plies": ..., "ts": ts},
  )
  ```

**Consumer**
- `web/src/views/WatchView.svelte:285-295`
  ```ts
  const prev = liveSlots[game];
  liveSlots[game] = { game, fen, ply, ..., runId: typeof p.run_id === 'string' ? p.run_id : (prev?.runId ?? null),
    moves: [...(prev?.moves ?? []), { ply, uci, san }].slice(-MOVE_LIST_CAP) };
  ```
  `runId` is *stored* and never *compared*. `prev.fen` of the dead run is then used as the SAN base (`sanFor(prev.fen, ...)`, line 284).
- `web/src/views/WatchView.svelte:315-340` — `onGameEnd` keys only on `p.game`, so a late `game_end` from the old run can end a *new* game in the same slot.
- `web/src/views/WatchView.svelte:469` — `liveInPlay` counts any slot with `ended === null`, so slots orphaned by a killed trainer (no `game_end` ever arrives) stay "IN PLAY".

**Symptom:** the trainer is restarted (watchdog/deploy/profile change) while a browser keeps its `/ws` open. `resetLiveSlots()` only runs on socket open (`:790`), so the grid keeps the old run's boards; the new run's game #3 appends its moves to the old run's move list, the featured board's SAN is computed from a foreign FEN (degrades to UCI), and the "N IN PLAY" chip stays inflated by dead games. A `game_end` from the old run can also blank a live board.

**Fix:** (a) stop dropping `run_id` in `journal.classify_line`'s `game_end` payload; (b) in `onLiveFrame`, if `p.run_id` differs from `prev.runId`, start a fresh slot instead of merging (and prune every slot whose `runId !== newestRunId` on a run change); (c) require `run_id` in `onGameEnd` for slot lookup. Longer term: make the wire id run-scoped (`{run_id}:{game}`) so no client can collide two runs.

**CONFIDENT** (id reuse and dropped `run_id` are both visible in code; the merge path is unconditional).

---

## 2. [HIGH] The server publishes `parallel_games=32`; the client renders a 16-cell grid keyed by `game % gridSize`

**Producer**
- `training/pipeline.py:1176` — `parallel_games=effective_parallel,` written into `metrics.json` every iteration.
- `data/metrics.json:67` — `"parallel_games": 32,` (current live run; `NIGHT_V2_PROFILE` sets 32).
- `server/api/train.py:99` — `snapshot = {**defaults, **data}` forwards it untyped to `/api/metrics` and the WS `metrics` frame.

**Consumer**
- `web/src/views/WatchView.svelte:183` — `let gridSize = $state(16); // desktop 4×4; shrinks on narrow viewports` (viewport-only; `parallel_games` is never read: `grep parallel web/src` → 0 hits).
- `web/src/views/WatchView.svelte:461` — `const cell = ((s.game % gridSize) + gridSize) % gridSize;`
- `web/src/views/WatchView.svelte:149-155` — the comment still asserts "iteration i owns [i*16, (i+1)*16)".

**Symptom:** with the current profile every cell is shared by two concurrent games (g and g+16). `liveList` picks "newest frame wins per cell", so each cell flips board, ply, last-move and move list back and forth between two different games as their moves land; clicking a cell features one game whose content is replaced by the other's next frame. The "LIVE GAMES" wall — the flagship view — is unreadable at the run's actual parallelism.

**Fix:** send the concurrency contract (`parallel_games`, already in the payload) and size/address the grid from it — e.g. `gridSize = next grid ≥ parallel_games`, or address cells by `game % parallel_games` with a paged/windowed grid. At minimum, when `parallel_games > gridSize`, group by cell instead of silently overwriting.

**CONFIDENT** for the arithmetic and the missing read; the visual symptom follows directly from `newest-fen-wins per CELL`.

---

## 3. [MEDIUM] `/api/metrics` fabricates a live snapshot when the file is missing, and the client labels it "LIVE TELEMETRY"

**Producer**
- `server/api/train.py:88-99`
  ```python
  defaults: dict[str, Any] = {"elo": None, "loss": None, "win_rate": None,
                              "games_played": 0, "elo_by_regime": {}}
  ...
  snapshot = {**defaults, **data} if isinstance(data, dict) else dict(defaults)
  ```
  A missing/unreadable/part-written `data/metrics.json` still yields **HTTP 200** with a fully-shaped payload (`trainer_alive`, `gate_in_progress`, `last_*` all computed as if a run existed). Nothing distinguishes "no run yet" from "run reported zeros".
- `server/api/train.py:132-134` — `metrics()` returns it directly; `server/telemetry.py:100-104` pushes the same dict every 10 s.

**Consumer**
- `web/src/views/WatchView.svelte:769` — `liveMetrics = m;` (`normalizeMetrics` returns non-null for any object, `:540-564`).
- `web/src/views/WatchView.svelte:825` — `const telemetryLabel = $derived(liveMetrics !== null ? 'LIVE TELEMETRY' : 'ILLUSTRATIVE DATA');`
- `web/src/views/WatchView.svelte:810-819` — `eloText`/`lossText`/`winRateText`/`gamesText` fall back to constants (`'1,625'`, `'0.384'`, `'54.7%'`, `'12,482'`) whenever a field is `null`.

**Symptom:** after a fresh deploy, a wiped `data/`, or a half-written metrics file, the Watch page shows the sample numbers as if they were live and labels the panel LIVE TELEMETRY — the exact dishonesty the panel's copy claims to avoid (`telemetryTip`, `:753-757`). `games_played: 0` also reads as a real count.

**Fix:** return `503 {"detail": "metrics not available"}` (or `{"available": false}`) when the file is absent/unparsable, and gate the client label on an explicit freshness marker (`updated_at` present and recent, or a new `source: "file"` field) rather than on `liveMetrics !== null`. Never default `games_played` to `0`.

**CONFIDENT.**

---

## 4. [MEDIUM] The watch-live contract stops at `{level, message}`: iteration/loss/eval and gate results are stringly-typed, and the real gate verdict has no consumer

**Producer**
- `training/pipeline.py:1141-1162` — the iteration event carries the facts the UI wants: `iteration`, `loss`, `policy_loss`, `value_loss`, `elo`, `arena_result`, `parallel_games`, `run_id`.
- `server/journal.py:134-137`
  ```python
  message = data.get("message")
  if message is None:
      message = json.dumps(data, sort_keys=True)
  return {"level": str(data.get("level", "info")), "message": str(message)}
  ```
- `server/telemetry.py:22-26` — the documented `log` schema is only `{"level": <str>, "message": <str>}`; no `iteration`/`gate` frame type and no version field exist on the `train` topic.
- `data/metrics.json` — the actual gate verdict is `sprt: {promote, reason, score_rate, threshold, rd, llr, sprt_verdict}` plus `champion_glicko`; `server/api/train.py:99` passes them through but `server/api/train.py:69-87` never documents them, and `web/src/lib/api/http.ts:41-66` does not type `sprt` (only the `[key: string]: unknown` escape hatch).

**Consumer**
- `web/src/views/WatchView.svelte:229-247`
  ```ts
  const text = typeof p.message === 'string' ? p.message : '';
  if (!text.startsWith('{')) return;
  const o = JSON.parse(text) as Record<string, unknown>;
  if (o.kind !== 'iteration') return;
  ```
  The client re-parses JSON the server just serialized into a string, and sniffs `kind` values no schema pins.
- No file in `web/src` reads `sprt`, `promote`, `score_rate`, `champion_glicko`, `policy_loss` or `value_loss` (`grep` → 0 hits).

**Symptom:** "gate results" have no contract at all — the page can only say "a title match is in progress" from a *heuristic* (`gate_in_progress`, `train.py:31-66`), never show the verdict that was actually recorded. Iteration number/Elo survive only because the client guesses at a double-encoded blob; a writer rename (`iteration` → `iter`, `elo` → `rating`) silently blanks the gate line and no test catches it. Per-iteration loss/eval never reach the UI.

**Fix:** give the `train` topic typed frames — `{"type": "iteration", payload: {...}}` and `{"type": "gate", payload: {promote, reason, score_rate, threshold, rd, ts}}` — and add a `v` (schema version) to the envelope. Until then, at least document the double-encoding in `telemetry.py` and type `sprt` in `MetricsSnapshot` so the verdict can be rendered instead of guessed.

**CONFIDENT** (behaviour is plainly in code); the "gate results undefined" half is a design gap, not a regression.

---

## 5. [MEDIUM] `last_seq` is a documented resync contract the server silently ignores, and per-topic `seq` restarts at 1 after the last subscriber leaves

**Consumer/doc (claims server resync)**
- `web/src/lib/api/ws.ts:5-6` — "`last_seq` is the last seq seen on that topic so the server can resync on reconnect."
- `web/src/lib/api/ws.ts:309` — `ws.send(JSON.stringify({ seq, type: 'subscribe', topic, last_seq: this.topics.get(topic) ?? 0 }));`
- `web/src/lib/api/ws.ts:283` — `if (typeof msg.seq === 'number') this.topics.set(msg.topic, msg.seq);` (accepts any value, including a lower one).

**Producer (never reads it)**
- `server/ws.py:269-293` — reads only `raw.get("type")` and `raw.get("topic")`; `last_seq` is never inspected, and the docstring (`:253`) does not even list it.
- `server/ws.py:139-140` — when the last subscriber leaves: `self._subs.pop(topic, None); self._seq.pop(topic, None)`.
- `server/ws.py:144-149` — "Subscribe-time snapshots share the feed's counter so a client replaying its last seen seq sees one monotonic stream per topic."

**Symptom:** the promise is false in two ways. (a) No gap is ever replayed or signalled — a reconnecting client silently loses whatever the journal tail dropped (`telemetry.py:120-125` advances the cursor on flush, and `ws.py:292` `seek_to_now()` deliberately skips the backlog of live frames). (b) `seq` is decreed monotonic per topic but is *reset to 1* when the topic empties, so a client that kept `lastSeq=812` receives `seq=3` after a quiet period. Today no consumer de-dupes or gap-checks on `seq`, so the visible impact is limited to the live-bridge being unable to detect a gap; any future `seq`-based logic will drop frames.

**Fix:** either honour the field (on subscribe, if `last_seq` is below the topic's current seq, send an explicit `{"type": "resync", "payload": {"gap": true, "from": last_seq}}` frame before the snapshot, and replay from the journal cursor), or stop sending it and document `seq` as connection-scoped. Do not reset `_seq` on unsubscribe if monotonicity across reconnects is the contract.

**CONFIDENT** for the ignored field and the counter reset; **SUSPECTED** for any current user-visible loss (no consumer uses `last_seq` today).

---

## 6. [MEDIUM] README and docs/ARCHITECTURE describe a Flask + SSE + React stack with endpoints the served app does not have

**Docs**
- `README.md:17` — "The dashboard streams moves, evaluations, training metrics, and even 9 parallel side games in real time via **Server-Sent Events**." (Also `README.md:27` "Flask Backend", `:47` "React Frontend".)
- `docs/ARCHITECTURE.md:66` — "The mode is set by the `play_mode` variable in `server.py` (line 170), toggled via `POST /api/train/mode`."
- `docs/ARCHITECTURE.md:505-511` — "Browsers connect to `/api/train/stream`… `new EventSource('/api/train/stream')`".
- `docs/TODO.md:51-54` — still claims "REST `/api/games` items use `id`, while the client's `GameArchiveEntry` … use `game_id`" and lists it as an open polish item.

**Code**
- `server/main.py:73-77` — the app serves `/api/{play,games,train,analyze}` plus `@router.websocket("/ws")`; `grep -r "train/mode\|train/stream\|EventSource\|text/event-stream" server/` → **no matches**.
- `server/main.py:94-95` — unknown `/api/...` paths cannot fall through to the SPA: `if full_path == "api" or full_path.startswith(("api/", ...)): raise HTTPException(status_code=404, ...)`.
- `server/db.py:150-151` — `SELECT g.id, g.id AS game_id, ...` — the alias the TODO still calls missing, already shipping since FS-2.

**Symptom:** an integrator who follows the docs builds an `EventSource('/api/train/stream')` client and gets a 404 — the SSE pipeline described at `ARCHITECTURE.md:480-513` (with `move`/`side_move`/`analysis` events) exists only in the legacy `training/server.py` Flask blueprint (`training/server.py:1`, `sse_event_queue`), which the FastAPI app never mounts. The README's "9 parallel side games / SSE" also understates and misdescribes the real 32-game `/ws` view. This is stale documentation for a *previous* stack, not a rename.

**Fix:** retire or rewrite `docs/ARCHITECTURE.md` §§1-10 against `server/` (`/ws` topics `lobby|train|game:{id}`, frame envelope `{seq, topic, type, payload, ts}`), fix the README line, and either mount the legacy blueprint under a clearly-namespaced prefix (`/legacy/train/...`) or delete it. Tick/rewrite `docs/TODO.md:51-54`.

**CONFIDENT.**

---

## Verified clean (checked, no finding)

- **Envelope integrity on every WS path.** `Hub.send` (`ws.py:210-216`), `Hub.send_to` (`:239`) and `_reject` (`:245-248`) all emit `seq/topic/type/payload/ts`; the client tolerates a non-string `topic` and unknown `type` without throwing (`ws.ts:280-285`), so a future frame type degrades to "ignored", not a broken socket.
- **Game snapshot fields match 1:1.** `engine.Session.snapshot` (`server/engine.py:89-102`) emits `game_id, fen, moves, status, winner, reason, in_check, last_move`; `GameState` (`web/src/lib/api/http.ts:16-26`) types exactly those. The comment at `web/src/lib/game.svelte.ts:240-242` ("snapshots do not emit `reason` yet") is stale — the server has emitted it since F-11 and the client already reads it at `:258-259`.
- **Arena ledger row shape agrees.** `db.list_arena_games` (`server/db.py:492-497`) → `run_id, regime, ckpt, opponent, games, wins, draws, elo, glicko_r, glicko_rd, ts, kind`; `ArenaResult` (`web/src/lib/api/http.ts:212-225`) types the same names (glicko extras land in the index signature, unread but harmless).
- **Error shapes.** No "200 with an error body" on the play/games routes: every rejection raises `HTTPException(status_code=..., detail=...)` (`play.py:37,50,69,93,108`; `games.py:29`; `train.py:127,129`), and the 429 middleware uses the same `{"detail": ...}` shape (`ratelimit.py:66`), which `http.ts:149-158` parses into `ApiError.status`/`message`. 409-vs-422 is used as the client expects in `game.svelte.ts:283-296`.
- **No subscribe/pump leak.** Re-subscribing the same socket is idempotent (`ws.py:124-127`), an overflow drop cancels the pump and closes with 1013 (`ws.py:181-200`), and the endpoint unsubscribes every joined topic in `finally` (`ws.py:318-320`). `GambitSocket.stop()` clears handlers/timers (`ws.ts:105-136`).
- **Journal tail survives trainer restarts and rotation.** `_reconciled_cursor` restarts on size shrink or `(st_dev, st_ino)` change (`journal.py:354-372`), and `seek_to_now` re-anchors at the *new* file's EOF (`:386-401`); the backlog read is windowed, not whole-file (`:211-241`).
- **Restart resilience of play games** (outside this persona but adjacent): `main.py:36-40` rehydrates active sessions before serving, and `db.restore_active` is self-migrating (`db.py:332-354`).

## Below threshold (noted, not ranked as findings)

- `server/api/analyze.py:78-79` says "Two in flight, the rest get a fast **503**", but the code at `:517-521` returns **200** with `{"available": false, "error": "analysis queue is full; retry shortly"}`. The public docstring (`:753-760`) documents the in-band style, so the comment is the odd one out; still, a client cannot distinguish "retry now" from "engine permanently unavailable". No consumer exists in `web/src` today.
- The `lobby` and `game:{id}` WS topics (`play.py:53-112`, `reaper.py:56-57`, `ws.py:295-315`) have **no client subscriber** — `web/src/views/PlayView.svelte` never imports `socket`; Play is REST-poll/mutation only. Both surfaces are dead contract surface that can rot silently (and already disagree in shape: `position` carries `move_number`, `state` carries the full snapshot).
- `GameArchiveEntry.ply_count` (`http.ts:108`) is typed, but the server sends `plies` (`db.py:152`). Nothing reads either field yet.
