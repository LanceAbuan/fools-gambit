# Pre-Exposure Security Audit — The Fool's Gambit (branch `fix/eval-scorer-name-shadowing`)

Reviewer persona: application-security, adversarial. Method: static reading of `server/**`, `web/src/**`, `scripts/*` entrypoints, `.github/workflows`, committed config. No service started, no tests/benchmarks run, no traffic sent, no repository file modified.

Threat model: the API is published to the internet through a Cloudflare tunnel so friends can play, on a box that also holds the training pipeline, checkpoints and SQLite. The only thing between the internet and the process is the tunnel — **there is no authentication layer, no WAF rule set, and no per-user identity anywhere in the app**.

---

## 0. Unauthenticated surface and what each route costs

Confirmed by reading every router: `play.router`, `games.router`, `train.router`, `analyze.router` are all included without a dependency (`server/main.py:73-77`); the only `Depends` in the codebase is `require_admin` on three `/api/train/*` POSTs that are itself 503 stubs (`server/api/train.py:125-154`).

| Route | Auth | Cost per request |
|---|---|---|
| `GET /api/health` | none | trivial |
| `POST /api/play/new` | **none** | creates a `Session`; `opponent=stockfish` + `color=black` **spawns a Stockfish subprocess immediately** (`play.py:47-48` → `engine.py:267-273` → `stockfish.py:115`); `opponent=nn` spends GPU on the opening MCTS |
| `GET /api/play/{gid}` | **none** | SQLite read; on miss rebuilds a whole session into the in-memory map (`engine.py:395-433`) |
| `POST /api/play/{gid}/move` | **none** | opponent reply: Stockfish UCI round-trip **or** GPU MCTS (32–256 sims), serialized per game only |
| `POST /api/play/{gid}/undo` | **none** | cheap, but it can resurrect a finished game and returns it to the lobby |
| `POST /api/play/{gid}/resign` | **none** | cheap + lobby broadcast |
| `POST /api/analyze` | **none** | **GPU**: Fool MCTS ≤400 visits; **CPU**: Stockfish depth ≤22 on a warm engine; **2 admission slots, Fool only** |
| `GET /api/games`, `GET /api/games/{gid}/pgn` | **none** | full archive enumeration; PGN rebuild replays every stored move; **not rate limited at all** |
| `GET /api/metrics`, `GET /api/checkpoints` | **none** | file read + full arena ledger replay; leaks run ids, champion tags, Elo, checkpoint filenames |
| `WS /ws` | **none** | accepts unlimited sockets; `train` subscribe does a metrics file read + ledger replay + 64 KB journal scan **per connection**; every frame is copied into every subscriber queue |
| `POST /api/train/{start,stop,reset}` | `X-Admin-Token`, constant-time compared, 503 without `FSG_ADMIN_TOKEN` | no-op stub today |

Rate limiting covers **POST only** (`ratelimit.py:59`), so the entire GET surface and all WebSockets are unbounded. Capacity 20 / refill 2.0 per second per client IP (`config.py:26-27`) — a limit that bounds *request rate*, not *concurrency* or *process count*, which is what makes findings 1 and 2 exploitable.

---

## Findings

### 1. BLOCKER — Unauthenticated game creation spawns an unbounded number of Stockfish processes

`server/api/play.py:44-55`, `server/engine.py:262-264`, `server/stockfish.py:103-123`

**Scenario.** One unauthenticated loop, no credentials:

```
for i in $(seq 1 400); do
  curl -s -X POST https://<tunnel>/api/play/new \
       -H 'content-type: application/json' \
       -d '{"color":"black","opponent":"stockfish","strength":"enlightened"}'
done
```

`color=black` makes `new_game` call `engine.opening_reply()`, which calls `_opponent_turn` → `stockfish.best_move` → `ensure()` → `SimpleEngine.popen_uci(...)`. Each request therefore leaves a live `stockfish.exe` process (Hash 16 MB + interpreter + process overhead, call it 25–40 MB) attached to a session that will not be reaped for `FSG_GAME_TTL_MIN` = 30 minutes. The token bucket allows a 20-request burst and then 2/s, i.e. ~120 new processes per minute sustained — 3,600 processes inside one TTL window. There is no global engine cap, no per-IP active-game cap, and no cost on the GET side to observe it. Even without `color=black`, one cheap `POST /move` per game spawns the engine.

**Evidence.**

```
server/engine.py:262-263
    with _lock:
        _sessions[session.id] = session
```
```
server/stockfish.py:115
    proc = chess.engine.SimpleEngine.popen_uci(path, timeout=PROCESS_TIMEOUT_S)
```
```
server/engine.py:117
MAX_CACHED_SESSIONS = 200
```
(`MAX_CACHED_SESSIONS` is documented as the bound, but it is only consulted on the *restore* path — `create_game` never checks it, and it does not count `_processes` at all.)

**Fix.** Global admission control for engines, not requests: a module-level `asyncio.Semaphore` (2–4) in `stockfish.ensure`/`engine.create_game`, and a hard cap on `len(stockfish._processes)` returning `503 engine capacity reached`. Additionally cap *active* sessions per client IP (e.g. 2) and evict the oldest finished session to make room. Cheaply observable via `/api/metrics` (`live_count`) so you can alert.

**Confidence: CONFIDENT** (direct code path, no hidden guard).

---

### 2. BLOCKER — `/api/analyze` parks unbounded worker threads on the Stockfish path, stalling the whole app

`server/api/analyze.py:688-700` and `server/api/analyze.py:773-781`

**Scenario.**

```
while true; do
  FEN="$(head -c 40 /dev/urandom | base64 | tr -dc 'a-k1-8/' | head -c 30) ..."   # any *distinct* legal FEN
  curl -s -X POST https://<tunnel>/api/analyze \
       -H 'content-type: application/json' \
       -d "{\"fen\":\"$FEN\",\"engines\":[\"stockfish\"],\"depth\":22,\"multipv\":5}" &
  sleep 0.5
done
```

Two requests/second (exactly what the token bucket permits) is enough. Each request calls `asyncio.to_thread(_stockfish_analyze_sync, ...)`; that worker thread immediately blocks on `_SF_LOCK` while the single warm engine runs a depth-22 MultiPV-5 search (seconds). Nothing throttles the *arrival* of these calls: the `_ANALYZE_SLOTS` semaphore is applied only inside `_fool_entry` (line 519) — the comment above the constant even describes this exact failure mode, and then implements it for one engine only.

The threads come from the **default** executor, which is the same pool used for `db.persist_session` (`play.py:41`), `db.restore_one`, `reaper` persistence and `journal`/`metrics` file reads. Once ~32 threads are parked on `_SF_LOCK`, every `POST /move` blocks on its SQLite write: gameplay for real users stops, the reaper stops retiring idle games, and memory keeps growing with the executor backlog. The same request also saturates the GPU through the Fool path (`_fool_analyze_sync` shares `champion.evaluator` with `model_server.best_move`, no shared lock), so unauthenticated analysis visibly degrades NN opponent moves.

**Evidence.**

```
server/api/analyze.py:76-80
# Admission control: _FOOL_LOCK serialises the actual MCTS, but an unbounded
# queue of to_thread callers still parks a default-executor thread each - 20
# concurrent requests (allowed by the burst limit) starved gameplay, SQLite
# writes and the reaper. Two in flight, the rest get a fast 503.
_ANALYZE_SLOTS = 2
```
```
server/api/analyze.py:691-692
    try:
        payload = await asyncio.to_thread(_stockfish_analyze_sync, board, depth, multipv)
```
(no `sem.acquire()` anywhere in `_stockfish_entry`; contrast `_fool_entry`, line 519.)

**Fix.** Move admission control to the route: one semaphore around the whole `analyze()` handler (or per-engine semaphores, stockfish included), fail fast with 503 when full, and run engine work on a **dedicated** `ThreadPoolExecutor(max_workers=4)` so analysis can never consume the executor that gameplay persistence depends on. Add a per-FEN/per-IP cooldown on top of the cache.

**Confidence: CONFIDENT.**

---

### 3. HIGH — Session cache can never evict: unbounded memory growth and unbounded lobby fanout, fed by an unauthenticated GET

`server/engine.py:425-432`, `server/ws.py:61-74`, `server/engine.py:145-147`

**Scenario.** `GET /api/games?limit=200` returns every `id` (`games.py:12-18`, unauthenticated, **not** rate limited). Then:

```
for id in $(curl -s https://<tunnel>/api/games?limit=200 | jq -r '.games[].id'); do
  curl -s https://<tunnel>/api/play/$id >/dev/null     # or /api/games/$id/pgn
done
```

Each call misses `_sessions` and rebuilds a full `Session` (board + `sans` + `ucis` + `fens`) into the process map. The eviction block that is supposed to keep this at 200 entries filters on `getattr(sess, "finished", False)` — but `Session` has `status: str`, never a `finished` attribute, so the generator is always empty and **nothing is ever evicted**. Every finished game also stays in the map for the process lifetime, because nothing removes it on finish/resign/reap.

The second-order effect is worse than the memory: `lobby_state()` serializes `engine.all_sessions()` with **no status filter**, and it is sent to every `lobby` subscriber on every `new`, `move`(finish), `resign`, `undo` and reaper tick. So the lobby payload grows with every game ever touched in this process, multiplied by the number of watchers — the intended 5-entry list becomes thousands of entries per fanout.

**Evidence.**

```
server/engine.py:429
                if key != gid and getattr(sess, "finished", False)
```
```
server/ws.py:64-73
    return [
        {
            "game_id": s.id,
            ...
        }
        for s in engine.all_sessions()
    ]
```
(`engine.all_sessions()` returns `list(_sessions.values())` — finished sessions included.)

**Fix.** Filter on `sess.status == "finished"` (and `key != gid`) in the eviction block; enforce the cap on every insert path (`create_game` too), evicting oldest-finished first and refusing new sessions once only active ones remain; filter `lobby_state()` to `status == "active"` (or to games updated in the last N minutes); rate-limit and require a game token for `GET /api/play/{gid}`.

**Confidence: CONFIDENT** (the predicate is provably dead code — `Session` never defines `finished`).

---

### 4. HIGH — The whole game archive, including PGNs, is world-readable and world-rebuildable

`server/api/games.py:12-18`, `server/api/games.py:21-31`, `server/db.py:145-178`

**Scenario.**

```
curl -s 'https://<tunnel>/api/games?limit=200'          # every game id, kind, opponent, result, timestamps
curl -s 'https://<tunnel>/api/games/<id>/pgn'           # full move list of anybody's game
```

There is no ownership concept at all: game ids are the only credential, and they are handed out by the listing endpoint. `kind` is caller-controlled but bound as a SQL parameter, so this is not injection — it is simple enumeration/disclosure of every game ever played, including games the player never published. `game_pgn` additionally forces a session rebuild (`engine.get_session`) before falling back to the DB replay, so it is also a cheap way to inflate the map from finding 3, and `build_pgn` replays every SAN through `board.parse_san` (CPU) for arbitrary ids with no rate limit.

**Evidence.**

```
server/api/games.py:13-18
def list_games(kind: str | None = None, limit: int = 50) -> dict:
    capped = max(1, min(limit, 200))
    if kind == "arena":
        return {"games": db.list_arena_games(capped)}
    return {"games": db.list_games(kind, capped)}
```
```
server/api/games.py:22-24
def game_pgn(gid: str) -> str:
    try:
        return engine.get_session(gid).pgn
```

**Fix.** If the archive is meant to be public (watch/leaderboard), say so explicitly and expose only `kind=arena` plus a curated "recent finished games" view. Otherwise add an unguessable per-game share token, scope `GET /api/games` to that player's token, and apply the same rate limiter to GETs. At minimum put GETs behind the token bucket so enumeration cannot be scripted at line rate.

**Confidence: CONFIDENT.**

---

### 5. MEDIUM — WebSocket has no auth, no connection cap, no subscribe cap, and no rate limit

`server/ws.py:251-315`, `server/ratelimit.py:58-61`, `server/ws.py:120-130`

**Scenario.** `scope["type"] != "http"` short-circuits the middleware, so `/ws` is completely unthrottled. A client opens N sockets and subscribes each to `train`; every subscribe runs `await asyncio.to_thread(metrics_snapshot)` (metrics file + **full arena ledger replay**) and `journal.backlog()` (backward 64 KB scan), then allocates a 512-slot queue and a pump task per (socket, topic). Every subsequent frame is copied into all N queues — N is attacker-chosen. Ten thousand sockets is a few thousand lines of trivial client code, and each gets its own `_Subscriber`, task and FD.

`_TOPIC` accepts `game:[A-Za-z0-9]+` of any length and there is no cap on `len(joined)` per socket; `ws.receive_json()` also has no message-size cap, so one giant frame is buffered in full before `_reject`.

**Evidence.**

```
server/ratelimit.py:59
        if scope["type"] != "http" or scope.get("method") != "POST":
```
```
server/ws.py:130
        sub.task = asyncio.create_task(_pump(self, topic, sub), name=f"hub-pump-{topic}")
```

**Fix.** Cap concurrent WS connections globally and per IP (e.g. 4), cap topics per socket, cap inbound frame size (uvicorn `--ws-max-size`), and gate `train` subscription behind a token or a simple proof-of-work/cooldown so the per-connect file scan cannot be amplified. Add a connection-rate bucket in the ASGI middleware for `scope["type"] == "websocket"`.

**Confidence: CONFIDENT** on the missing controls; SUSPECTED on the practical ceiling (depends on uvicorn's `--limit-concurrency`/FD limits, which are not set in the launcher).

---

### 6. MEDIUM — The committed launcher binds the unauthenticated API to `0.0.0.0`, so the tunnel is not the only ingress

`scripts/launch_web.cmd:6`, `server/config.py:11-18`

**Scenario.** The documented LAN/tunnel entry point is:

```
".venv\Scripts\python.exe" -m uvicorn server.main:app --host 0.0.0.0 --port 8000
```

That publishes every unauthenticated route above on all interfaces: any device on the LAN/router (guest Wi-Fi, a compromised IoT box, a port-forward someone added later) reaches `http://<lan-ip>:8000/api/play/new` without going through Cloudflare — no WAF, no tunnel policy, no access log there. Because `allow_origins` defaults to `http://localhost:5173` and `allow_credentials=True` with `allow_methods=["*"]`, any page served from that dev origin (or any origin added to `FSG_ORIGINS` for convenience) gets credentialed cross-origin access to the entire API.

**Evidence.**

```
scripts/launch_web.cmd:6
".venv\Scripts\python.exe" -m uvicorn server.main:app --host 0.0.0.0 --port 8000 ^
```
```
server/main.py:65-70
        allow_origins=ALLOWED_ORIGINS,
        allow_credentials=True,
        allow_methods=["*"],
```

**Fix.** Bind `127.0.0.1` and let `cloudflared` be the only listener (that is already the `scripts/serve.py` default at line 19 — the `.cmd` contradicts it). If LAN access is genuinely wanted, put a second uvicorn instance on a separate port with an auth dependency. Set `allow_credentials=False` (there are no cookies — it buys nothing) and never ship a permissive `FSG_ORIGINS`.

**Confidence: CONFIDENT** on the bind and CORS defaults; SUSPECTED that the tunnel currently uses loopback (no cloudflared config is committed, so the forward target cannot be verified from the repo).

---

## Severity counts

| Severity | Count |
|---|---|
| BLOCKER | 2 |
| HIGH | 2 |
| MEDIUM | 2 |
| LOW | 0 |

---

## Verified clean

Read and checked, no issue found:

- **SQL injection** — all queries in `server/db.py` are parameterized (`?`), including the only string-built query, `list_games`, where `kind` is appended as a bound parameter (line 157) and `limit` likewise (line 160). The `f"SELECT {_GAME_COLUMNS} ..."` interpolations (lines 344, 367) use a module constant with no user input.
- **Path traversal in the SPA fallback** — `server/main.py:96-99` resolves the candidate and requires `is_relative_to(WEB_DIST.resolve())` **and** `candidate.is_file()` before serving; `/api` and `/ws` prefixes are 404'd first. `StaticFiles` is mounted from a fixed directory. No traversal.
- **Move / FEN input validation** — `MoveIn.from_sq`/`to_sq` are anchored `^[a-h][1-8]$` with a `Literal` promotion (`play.py:28-30`); the move is re-validated against `board.legal_moves` (`engine.py:284-288`). `analyze._parse_fen` goes through `chess.Board()` and returns 422 on `ValueError` (`analyze.py:305-310`). No raw UCI/SAN injection reaches Stockfish — the engine is given a `chess.Board`, never a string.
- **XSS in the client** — no `{@html}`, `innerHTML`, `eval`, or `new Function` anywhere in `web/src`. Journal/`log` payloads (`WatchView.svelte:116,230`), API error details (`game.svelte.ts:178`) and PGN text are rendered as Svelte text nodes, so trainer/journal content is HTML-escaped.
- **Secrets** — no token, key or tunnel credential is committed. `.env` is gitignored, only `.env.example` with placeholders is tracked; `HF_TOKEN` is read from the environment in `training/hf.py` and `training/trainer.py` and never logged or echoed to a client. CI (`.github/workflows/ci.yml`) uses no custom secrets.
- **Admin surface** — `require_admin` (`train.py:125-129`) uses `secrets.compare_digest`, fails closed with 503 when `FSG_ADMIN_TOKEN` is unset, and only guards endpoints that are currently 503 stubs. `/api/metrics` and `/api/checkpoints` leak run ids / tags / filenames, but nothing that authenticates anything.
- **WS topic injection** — topics are matched against a fixed regex; `game:{id}` is looked up through `engine.get_session` (SQL-bound) and unknown ids are rejected with an error frame, not a crash. Non-object frames are rejected instead of raising (`ws.py:270-274`).

### Residual risks noted, not ranked (outside the internet-reachable surface)

- `server/model_server.py:83` loads the champion with `torch.load(..., weights_only=False)`, and `_resolve_ckpt_path` (lines 62-69) accepts absolute paths and `..` from `runs/*/champion.json`. Newest-`mtime`-wins means dropping a `champion.json` + `.pt` pair into any `runs/<regime>/` hijacks the served model and executes arbitrary pickled code as the server user. Not reachable over HTTP today (no upload/write endpoint), so this is a local trust-boundary note for whoever gets shell/file access to the box — but it is the one place where "training output" is fully trusted.
- `POST /api/analyze` has no `max_length` on `fen` and uvicorn is started without a body-size limit, so a multi-megabyte JSON body is buffered and copied by pydantic before `chess.Board()` rejects it.
