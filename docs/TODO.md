# TODO — The Fool's Gambit v2

Living checklist. Detailed design lives in `docs/UPGRADE_PLAN.md`; this file tracks what's next.
Rule: update on every execution step (same as the plan doc).

## Optimization rollout — night-v3 (2026-12-17)

Applied for the next fresh run (live `night-v2-2026-12-09d` stays untouched; `NIGHT_V2_PROFILE` stays byte-identical for resume safety):
- [x] **`NIGHT_V3_PROFILE` + `--profile night-v3` / `FSG_PROFILE=night-v3` launcher path**: EMA shadow (`ema_decay=0.999`, gates/exports from iteration 20), 64 optimizer steps/iteration instead of 96 (less replay-reuse pressure; buffer remains 40k for the 4 GB pagefile memory bound), gate markers 720 min instead of 180 min (less wall-clock spent gating), full 600 self-play sims, `rust_workers` backend, 104-plane WDL net, fastpath.
- [ ] **Stockfish calibration after GPU training stops**: run `scripts/bench_sf.py` once the live trainer is stopped or on a separate window; do not run GPU benchmarks while training.
- [ ] **Diagnose frozen-eval regression**: eval set was frozen from old replay examples whose targets drift from current self-play; rebuild a fixed-position eval set or compare against a fixed reference teacher before judging the next run.
- [ ] **Next-run hardware check**: confirm GPU utilization/memory with `night-v3` (rust fleet + 600 sims); only then consider a larger net.
- [ ] **Gate/Elo hardening (deferred)**: avoid overlapping marker + iteration gates generically; scope ledger checkpoint tags by run/regime.

## Review round 10 — status (2026-12-17 static review)

Fixed and tracked through PRs #389-#392 (on top of round 9 through #388):
- Web (#389): run ordering by server event timestamps/superseded-run watermark, legacy run-id normalization, mutation-failure resync/locked state, body-read timeout/abort mapping + timeout fallback timer, localStorage guards, PGN/Replay dialog state resets; tests added.
- Backend (#390): claimable-draw/checkmate opponent-turn guard with preserved repetition history; cross-run legacy pin relocation + explicit pin failure; generation-safe resolve/fallback registration; bounded WS unsubscribe/revoke transport teardown; analyze input/body bounds + generic FEN errors; retained champion signature refresh; metadata UTF-8/RecursionError/finite guards; cancellation-isolated shutdown with opponent executor drain/reset.
- Training (#392): resume identity mismatches abort instead of falling back; per-side resignation streaks; eval manifest present-invalid rejection; spool transient OSError retry + RecursionError handling; persisted carry-claim distances; buffer-omitted restore reconciliation; legacy side-game eval snapshot/lifecycle locks; shadow fixture failed-end filtering + eval run_id; Rust search raw-count bridge; EMA release; profile signature missing fields; spool opponent mapping/filename sanitize; glicko overflow; malformed JSON/bool validation; sequential map-games parity.
- Rust/ops (#391): Rust selfplay raw count sampling + log-space temperature + committed parent visit selection + ep validation + numeric ORT dylib sorting/POSIX venv probing + POSIX CUDA preload; backup destination overlap rejection + meta sidecar copy/prune; bounded legacy metadata restore; watchdog heartbeatless run identity reset; source-scoped live slot identity; accurate smoke/gate backend reporting; promotion ledger dedupe; stable benchmark seeds/brackets/puzzle validation; skill clamp; journal field type validation; CI backup meta sidecar smoke.

Still open (accepted/deferred):
- [ ] **Checkpoint/Elo identity scope** — checkpoint tags are global across runs; ledger replay can merge same tags across runs/regimes (gate opening FENs are now durable in ledger rows).
- [ ] **ORT provider reporting** — `used_cuda`/`providers` report registration intent; verify actual provider assignment when an ort runtime API is available.
- [ ] **Current-run artifacts on owner "go"** — stamp effective profile into `run.json` (automatic on resume) and freeze `eval_set.npz` + manifest for `night-v2-2026-12-09d` (automatic on resume); restart web/trainer/tunnel and verify.

## Review round 9 — status (2026-12-17 static review)

Fixed and tracked through PRs #384-#387 (on top of round 8 through #383):
- Web (#384): 45s per-action timeouts for newGame/move/undo/resign and action timeouts no longer mark backend offline; response body reads map timeout/abort before validation; fallback abort listeners cleaned/reason preserved; legacy empty run_id normalized across reducer/UI with newer-run game_end handling; empty regime bars filtered + regime caption scoped; unavailable guard for Arena/Streak; Retry actions in Play PGN and archive Replay; independent in-flight create/load guards prevent duplicate POST/auto-retry races and WS-error loading flips.
- Backend (#385): model_server split fast metadata lock from serialized load pipeline with generation-guarded shutdown commits, current-channel identity separated from pinned last-served models, refreshed stat signatures, locked resolution caches; analyze tracks in-progress Stockfish spawn so shutdown kills it; WS overflow cancels all socket subscriptions/force-closes transport and Hub.close drains tasks; engine NN capacity raises retryable 503 with rollback/cap instead of Fool substitution, dedicated bounded opponent executor, shutdown per-session isolation; stockfish stop cancellation-safe; journal float overflow/finite guards + bounded backlog/trailing partial handling; telemetry preserves all terminal frames; DB/model registry overflow-safe metadata + non-fatal startup backfill; weights_only model loads.
- Training (#386): Gumbel raw priors (no root noise) and raw root visits for sampling, forced-playout counts only policy target; PGN headers/Result/FEN export fixed; resume heavy state released, bufferless deferred states retained, regime config hash + union drift detection, starved-retry counters saved; eval-set manifest verification + bufferless-state skip; all-failed collection guard; archive opponent/termination; legacy server validation/side-game lifecycle cleanup; MetricHistory isolated; replay backend single-lock snapshot; stockfish POV/depth restore; encoder decode bounds; glicko validation; shadow parity run filter; SF label opening/termination fixes.
- Rust/ops (#387): gambit_core FEN 1-6 field defaults + stale castling sanitization, clock-aware v2 encoder FEN comparison, non-panicking ORT missing-dylib error + fallbacks, README onnx/ORT docs; backup stream-close before hash, numeric state names incl. sequence/nobuf + newest buffered retention, champion checkpoint namespacing, RunId reserved/trailing checks, non-dry-run backup smoke test; manifest/channel publication for manual promote/restore, Glicko sigma + safe state metadata sidecar; repo-rooted watchdog port ownership; feeder validation/replay status; verify_gate positive/even rounding; stable benchmark seeds/empty guard/0-score bound/mover-signed agreement/per-row puzzle validation; ONNX resolved fixture refresh + staged publish; cross-platform Rust worker dylib/CUDA; CPU-only selfplay benchmark; journal stream '*'/malformed handling; SF full-strength normalize; atomic warmstart save; median search benchmark.

Still open (accepted/deferred):
- [ ] **Checkpoint/Elo identity scope** — checkpoint tags are global across runs; ledger replay can merge same tags across runs/regimes (gate opening FENs are now durable in ledger rows).
- [ ] **ORT provider reporting** — `used_cuda`/`providers` report registration intent; verify actual provider assignment when an ort runtime API is available.
- [ ] **Current-run artifacts on owner "go"** — stamp effective profile into `run.json` (automatic on resume) and freeze `eval_set.npz` + manifest for `night-v2-2026-12-09d` (automatic on resume); restart web/trainer/tunnel and verify.

## Review round 8 — status (2026-12-17 static review)

Fixed and tracked through PRs #379-#382 (on top of round 7 through #378):
- Web (#379): bounded run-scoped live slot retention (active/finished caps + oldest eviction) with legacy empty-run/game_end-first handling; tolerant live/game_end schemas matching server empty fields; WS control frames no longer reset lastSeq/heartbeat; WS errors no longer invalidate in-flight authoritative loads; load-target snapshots/positions guarded and failed same-id reload restores playing status; autoRetryLoad error/session guarded with reconnect using current session; position syncs queued across load/submit; newGame guarded during loading/submitting and Start button disabled; default HTTP timeout with combined AbortSignal; HomeStatus available precedence, demo draw reasons, PGN retry, checkpoint signature/periodic refresh, empty regime filtering.
- Backend (#380): analyze cache probed with cheap cached champion identity before admission with terminal handling first and re-check after resolution; model_server bounded LRU champion cache + stale ref/failure pruning + stat-only channel signature; finished-session eviction skips locked mutation/session sessions; cancellation cleanup catches BaseException across play mutations/persist and new-game preparation runs off-loop with snapshot/drain opponent search; journal skips overlong lines in bounded chunks + stable first-line file keys; telemetry bounds log/live/game_end frames and buffered events, shuts down train executor on stop, timestamps metrics cache after completion; DB migration memoized per process/DB reset; ratelimit meters expensive GETs and uses O(1) OrderedDict eviction; analysis shutdown drains in-flight workers/force-drops busy Stockfish and startup clears leftover engines.
- Training (#381): Gumbel `_completed_q` uses visit-weighted mixed value; ONNX pointer validated (version/existence/hash) with re-export on mismatch and fail-fast initial export; rust_workers requires WDL/4672/root censored policy; eval-set spool maps policy_masked; SF data root/censored labeling, safe UCI parsing, None evaluation fallback; Stockfish batch eval fills omitted moves conservatively and restores depth; play_game PGN replay fixed; starved retry iteration counters persisted/restored; spool claim reconciliation independent of current backend; gumbel config validation/empty survivor guard; play_match_game terminal re-check; stable temperature selection; unique same-step state filenames + nobuf state protection.
- Rust/ops (#382): gambit_core FEN turn/castling parity + canonical encode FEN comparison, bounded perft depth, profile-aware ORT dylib lookup, retryable ORT environment init; backup RunId/path validation, stream-copy verification, single-instance mutex, numeric source sort; watchdog repo-scoped port-owner kills, fail-safe run cleanup, feeder heartbeat/stall supervision; verify_gate auto backend/None handling; SF opening retries/skips; ONNX temp+verify+atomic replace; promotion validation/floors/evidence hashes; run-aware journal stream validation; explicit restore ratings; weights_only checkpoint loaders; CI Python ORT dylib path + cross-platform lookup, PS 5.1 parse + backup smoke test, staging push CI, onnx feature build docs.

Still open (accepted/deferred):
- [ ] **Checkpoint/Elo identity scope** — checkpoint tags are global across runs; ledger replay can merge same tags across runs/regimes (gate opening FENs are now durable in ledger rows).
- [ ] **ORT provider reporting** — `used_cuda`/`providers` report registration intent; verify actual provider assignment when an ort runtime API is available.
- [ ] **Current-run artifacts on owner "go"** — stamp effective profile into `run.json` (automatic on resume) and freeze `eval_set.npz` + manifest for `night-v2-2026-12-09d` (automatic on resume); restart web/trainer/tunnel and verify.

## Review round 7 — status (2026-12-16 static review)

Fixed and tracked through PRs #374-#377 (on top of round 6 through #373):
- Web (#375): loadGame stateRevision guard rejects stale state responses; auto-retry guard persists per gameId; applyRemoteState load-target guard prevents replacement sessions being overwritten by a superseded load; tests added.
- Backend (#377): session insertion/eviction centralized so create_game and rehydrate_active enforce MAX_CACHED_SESSIONS (oldest finished by last_activity evicted; active sessions retained and logged); journal tail reads/classification are bounded chunks run off-loop on a dedicated train I/O executor with cursor identity/ownership kept under train_feed_lock and drained to EOF per flush; train metrics snapshots are single-flight cached and train subscribe/tail/backlog I/O isolated from the gameplay persistence executor; unsubscribe acknowledgements use the bounded control-send timeout -> disconnect; Stockfish analysis watchdog abort synchronized with successful completion and timer cancelled/joined; explicit non-string/null WS tokens fall back to the play cookie.
- Training (#376): fresh rust_workers runs publish the initial ONNX pointer before collect; spool claim persistence uses absolute buffer distances and carries failed committed claims across saves with recover_spool_claims_status; sf data honors Gumbel improved policy/chosen_move and ply-based temperature; resignation check precedes recording so moves/examples/PGN/stream counts stay aligned; Stockfish batch eval uses get_top_moves; CriticGame mover-POV values; legacy MCTS parent-perspective child selection; trainer UTC import; tests updated.
- Rust/ops (#374): backup destinations namespaced by $RunId; state/checkpoint retention pruning uses numeric keys and protects every current manifest artifact; launcher static assertions updated.

Still open (accepted/deferred):
- [ ] **Checkpoint/Elo identity scope** — checkpoint tags are global across runs; ledger replay can merge same tags across runs/regimes (gate opening FENs are now durable in ledger rows).
- [ ] **ORT provider reporting** — `used_cuda`/`providers` report registration intent; verify actual provider assignment when an ort runtime API is available.
- [ ] **Current-run artifacts on owner "go"** — stamp effective profile into `run.json` (automatic on resume) and freeze `eval_set.npz` + manifest for `night-v2-2026-12-09d` (automatic on resume); restart web/trainer/tunnel and verify.

## Review round 6 — status (2026-12-16 static review)

Fixed and tracked through PRs #369-#372 (on top of round 5 through #368):
- Web (#371): failed/timed-out game-state fetch preserves the created identity with an explicit Retry loading game action and one guarded auto-retry; getGameState load/sync use a 10s timeout; a matching authoritative WS snapshot flips loading to playable and a late GET failure cannot overwrite it; error dismissal moved into the play store so it cannot resurface/re-run onError after remount; AppShell closed-menu activations no longer steal brand-link focus.
- Backend (#370): WS malformed JSON rejects RecursionError/plain ValueError safely; _reject send timeout becomes a disconnect; Stockfish watchdog timeout converts EngineTerminatedError to the canonical timeout report; per-IP admission counts legacy bare-SHA client keys alongside HMAC keys; per-game Hub sequence entries are skipped while subscriber-less and evicted on unsubscribe/revoke/close.
- Training (#369): Stockfish bounded shutdown helper replaces the nonexistent _call_with_timeout/close path; per-game RNGs derive child seeds from the persisted bit-generator stream instead of Generator.spawn; spool claims commit only when their rows are inside the persisted 30k window (withheld claims stay in claimed/ for recovery); semantic restore falls back lazily across older state files with fresh objects; claim recovery/quarantine failures are logged and preserved; Gumbel search consumes the full simulation budget including odd remainders.
- Rust/ops (#372): backup retention pruning runs only after the new manifest is published and destination pointer checkpoints stay protected; watchdog trainer matching requires the scripts path segment (bench_train.py cannot mask/kill it); CI Rust job runs cargo test/clippy with --features onnx plus onnxruntime dylib path so ORT fixture parity executes.

Still open (accepted/deferred):
- [ ] **Checkpoint/Elo identity scope** — checkpoint tags are global across runs; ledger replay can merge same tags across runs/regimes (gate opening FENs are now durable in ledger rows).
- [ ] **ORT provider reporting** — `used_cuda`/`providers` report registration intent; verify actual provider assignment when an ort runtime API is available.
- [ ] **Current-run artifacts on owner "go"** — stamp effective profile into `run.json` (automatic on resume) and freeze `eval_set.npz` + manifest for `night-v2-2026-12-09d` (automatic on resume); restart web/trainer/tunnel and verify.

## Review round 5 — status (2026-12-16 static review)

Fixed and tracked through PRs #365-#367 (on top of round 4 through #364):
- Web (#366): serialized silent refresh with request/revision guards preserving errors, created game/session identity published before fallible state fetch via loadGame, mobile menu focus restored on Escape/same-route links, replay live move/check/turn status, dismissed errors preserved across demo, onError keyed by errorSeq, production source maps disabled, extended e2e assertions.
- Backend (#365): absent forwarded-header fail-closed, analysis admission slots held until worker exit + admitted champion resolution + Stockfish lock/timeout/drop-respawn, narrow permanent model errors and cache only permanent manifest fallbacks/failures, DB persist_version authoritative (nullable) + HMAC client admission bucket, bounded WS reject/rate-limit sends + shielded cleanup before release, ONNX verify OSError tolerance.
- Training + Rust/ops (#367): legacy MCTS Stockfish mover-POV crash-safe leaf eval (no Black flip, cache invalidated on failure), heartbeat stage_ts/collect_timeout_s + watchdog bounded collect tolerance without masking starvation, feeder game_end + persistent slot cursor + source=feeder excluded from trainer slot cursor + per-line journal close + prune-safe listing, finite Elo validation on state save/restore/champion/pending-gate + allow_nan=False, elapsed_minutes refreshed before every state save, buffer-OOM withholds spool claims and skips acknowledgement, starved metrics count accumulated games, random rust worker launch salt, rust_workers fsync/cleanup + model pointer path confinement, backup_run PowerShell 5.1 File.Replace fix + staged pointer/DB/manifest publication after verification, watchdog run-scoped fleet/feeder processes and state lifecycle + completion cleanup + ALERT_FLEET always consumed + atomic state + missing/corrupt state reset + web tree/port kill, ort_eval all-platform copied dylib lookup.

Still open (accepted/deferred):
- [ ] **Checkpoint/Elo identity scope** — checkpoint tags are global across runs; ledger replay can merge same tags across runs/regimes (gate opening FENs are now durable in ledger rows).
- [ ] **ORT provider reporting** — `used_cuda`/`providers` report registration intent; verify actual provider assignment when an ort runtime API is available.
- [ ] **Current-run artifacts on owner "go"** — stamp effective profile into `run.json` (automatic on resume) and freeze `eval_set.npz` + manifest for `night-v2-2026-12-09d` (automatic on resume); restart web/trainer/tunnel and verify.

## Review round 4 — status (2026-12-16 static review)

Fixed and tracked through PRs #360-#363 (on top of round 2/3 through #359):
- Web (#360): silent Play position refresh, game-before-session publish/reconcile, error occurrence dismissal, topic-scoped Play WS errors, Home live-count clock/disconnect reset, replay modifiers + last-move/check highlights + readable board description, mobile menu close on link/Escape.
- Backend (#361): duplicate forwarded-header fail-closed, journal identity preserved across vanished ticks, model negative cache stat/TTL/permanent-error handling, Fool analysis shared NN search slots + hard/lock timeout, analysis shutdown lock safety + startup reset, unreadable registry/ONNX tolerance, PGN current-session check, WS rate-limit close locking + shielded cleanup, bounded persisted-version map, persisted hashed client admission bucket across rehydrates.
- Training (#362): starved retry accumulation + claim-only progress + post-wait elapsed persistence, journal-slot resume scan across active/backups, sequential/SF failed-slot closure, v1 Rust search reroute/history rejection + Rust encode_batch prev_fens fastpath, strict/warn profile regime signature fields, champion filename tag/fallible finite Elo, Stockfish cache sync, champion dir fsync + durable gate journal, rust supervisor early-clean-exit restarts + zero-worker guard.
- Rust/ops (#363): trusted-proxy X-Forwarded-Proto for Secure cookies, terminal sixth-ply opening retry, evaluator error early search/game abort, backup fail-closed dangling pointer + copied-pointer snapshot checkpoint resolution + configured archive DB, watchdog run-scoped relaunches/budget+alert reset/completion fleet-feeder gate/serve.py process matching.

Still open (accepted/deferred):
- [ ] **Checkpoint/Elo identity scope** — checkpoint tags are global across runs; ledger replay can merge same tags across runs/regimes (gate opening FENs are now durable in ledger rows).
- [ ] **ORT provider reporting** — `used_cuda`/`providers` report registration intent; verify actual provider assignment when an ort runtime API is available.
- [ ] **Current-run artifacts on owner "go"** — stamp effective profile into `run.json` (automatic on resume) and freeze `eval_set.npz` + manifest for `night-v2-2026-12-09d` (automatic on resume); restart web/trainer/tunnel and verify.

## Review round 2/3 — status (2026-12-15 static reviews)

Fixed and tracked through PRs #320-#358: backup champion retention/integrity, web path/agent docs, Play state races/contrast/async guards, watch/training/archive fixes, server WS send serialization + inbound frame rate limit + duplicate-subscribe no-op + token recheck/close locking, auth-before-rehydrate capability check, async session restore, trusted-proxy client IP resolution/parsing, lifespan shutdown isolation/partial-startup cleanup, Stockfish spawn lock/timeouts/analysis shutdown, model fallback/negative caching/transient retry, Rust ORT error propagation + CPU commit fallback + missing-output errors, ORT input/validation/encoder/soft-resign fixes, PCR parity, Rust v2-search guard, eval-set fp32/atomic/provenance, archive opening FENs, distill RNG, worker opening salt, watchdog progress-based liveness + process scoping + per-root mutex + restart budget + feeder backoff + log rotation, gate openings persisted in ledger, gate pending-marker reconciliation, no-progress unique checkpoint tags, failed parallel live-slot closure + persisted slot cursor, v1 evaluator history parity, rust_workers v2 guard/starvation retry, profile signature search/playout fields, champion pointer hardening, full FEN sync, ledger/metrics locking+fsync, fleet/feeder fail-closed rust_workers guards, health retry UI, Vite proxy same-origin alignment, PGN fixes, route titles/focus, chart data tables, replay aria-current/read-only board, journal line_id dedupe + bounded memory + scroll focus, local freshness normalization, mobile/a11y/real-backend e2e coverage, demo e2e stabilization.

Still open (accepted/deferred):
- [ ] **Checkpoint/Elo identity scope** — checkpoint tags are global across runs; ledger replay can merge same tags across runs/regimes (gate opening FENs are now durable in ledger rows).
- [ ] **ORT provider reporting** — `used_cuda`/`providers` report registration intent; verify actual provider assignment when an ort runtime API is available.
- [ ] **Current-run artifacts on owner "go"** — stamp effective profile into `run.json` (automatic on resume) and freeze `eval_set.npz` + manifest for `night-v2-2026-12-09d` (automatic on resume); restart web/trainer/tunnel and verify.

## Current execution plan (2026-12-04 audit)

The current prioritized plan is split into two companion documents:

- [High-level execution plan](plans/2026-12-04-high-level.md) — workstreams,
  sequencing, milestones, risks, ownership, and acceptance gates.
- [Technical implementation plan](plans/2026-12-04-technical.md) — task-level
  file ownership, implementation steps, regression tests, and rollback notes.

Execution order is binding until the plan is re-triaged:

1. Training-signal and evaluation correctness.
2. Crash durability, resume fidelity, and atomic artifact publication.
3. Measurement integrity, promotion statistics, and rating provenance.
4. Authorization, admission control, and resource bounds.
5. Backend persistence, WebSocket, and chess-rule correctness.
6. Reproducible dependencies, deployment, and one canonical frontend.
7. Regression-test hardening and CI coverage.
8. Measurement-gated performance optimization.

### Implementation PRs (2026-12-04)

- #242 — high-level and technical execution plans.
- #243 — dependency, launcher, CI, and documentation hardening.
- #244 — training correctness, durability, measurement, and spool claims.
- #245 — Svelte/React contract fixes and canonical Svelte artifact serving.
- #246 — Rust search, FFI, and ORT contract correctness.
- #247 — backend lifecycle, persistence, admission, and capability tokens.
- #248 — combined integration branch for CI validation.
- #249 — watchdog heartbeat gating, single-instance mutex, and fleet-alert
  consumption (depends on the trainer heartbeat in #244).

Additional hardening now carried by the integration branch: atomic WebSocket
sequence allocation/enqueue, hub shutdown cleanup, per-IP/global connection
caps, per-socket topic caps, inbound frame-size limits, same-origin WebSocket
admission, continuous trainer heartbeats with progress-gated watchdog recovery,
an indexable ring replay buffer, single-decode spool ingestion,
non-destructive state-container verification, and hash-verified backups with
dry-run retention.

The owner has directed implementation to proceed without running project code,
tests, builds, servers, or training on the development PC. Changes must be
statically reviewed and committed in small slices; runtime verification remains
a later, explicitly scheduled gate.

## Automation review loop (2026-12-05)

Continuous 3-minute review/TODO/merge automation. Each cycle is logged in
`docs/reviews/automation-progress.md` (rolling last 5 reports; older entries
archive to `automation-progress-archive.md`).

- [x] **Training review CI compatibility** - PR #250 (`f1f4a1e`, merged
      `c6486df`): SPRT early stopping no longer passes a new `sequential=`
      keyword through overridable `Arena.run` implementations; the sequential
      flag is scoped to the match iterator instead. Six CI failures fixed.
- [x] **Backend review CI compatibility** - PR #251 (`a378a06`, merged
      `5e4ee11`): journal handoff regression test now tolerates the seed line
      in the replayed backlog. One CI failure fixed.
- [x] **Svelte frontend review fixes** - PR #253 (`0a44b67`, merged
      `aa54262`): run-scoped live state across disconnects, honest reconnect
      evidence, run-scoped `game_end`/finishes, journal dedupe + outer replay
      marker, token-aware state/PGN calls, orphan cleanup, undo/resign in-flight
      guards, nested `<main>` removal, nav/theme/board/journal accessibility.
- [x] **React legacy parity** - PR #255 (`2246871`, merged `c50152b`):
      token-aware state/PGN calls, run-scoped live-slot keys and `game_end`,
      disconnect clearing, content-based journal dedupe, undo/resign in-flight
      guards, and orphaned-live-game cleanup. The legacy client is not served
      by `server/main.py`, but no longer drifts on these contracts.
- [x] **Ops/CI review fixes** - PR #257 (`8901b8d` + `8b116fa`, merged
      `f84ff8d`): ONNX-feature build + `FSG_REQUIRE_ORT` self-play gate,
      Windows PowerShell parse/launcher job, watchdog liveness endpoint,
      progress-only crash budget, abandoned-mutex handling + `finally`
      release, low-drive-aware spool pruning, and atomic backup/manifest
      replacement. ORT dylib discovery now uses the installed package path.
- [ ] **Rust core review fixes** - `gambit_core/`: history-aware batched-wave
      collisions, non-ASCII UCI panic, public `SearchConfig` validation bypass,
      non-finite evaluator outputs, ORT output geometry checks, terminal-ply
      labelling, soft-resignation recovery, fullmove-zero normalization.
- [ ] **Residual measurement risk** - MEAS-001 fixed-N frozen-anchor evaluation
      remains open; call it out in every review report until closed.

## Standing review loop (user mandate)

After every milestone — and on any "review" request — run the full loop (encoded in
`.opencode/agents/orchestrator.md`): visit **every** page in a real browser at mobile **and** desktop
sizes → screenshot each → actually read the screenshots and audit them → test the backend and real
functionality end-to-end → list **every** defect and improvement found → add to this file → fix →
repeat. When the loop converges (clean sweep), switch to optimization: benchmark training
algorithms/configs (sims/sec, games/hour, strength per wall-clock hour) and log results here + §13.

**Enforcement:** automation roster trimmed at user request (2026-11-21) — the health monitor,
hourly review loop, and 5-min code patrol were **removed**. The one surviving automation is the
**`delegation-loop`** v2 (`aut_1fed98df3001bs0GXJENZPI6dA`, every 10 min): integrates finished worker
slices (scoped verification → scoped conventional commit → push → tick FS checkbox) when the tree
holds exactly one worker's files, and spawns the next open Finish-line slice's worker when the tree
is clean — FS-9 tunnel + FS-10 training start are hard-gated to the user in its prompt. **Every fire
appends an audit line to gitignored `data/heartbeat.log`** (watch: `Get-Content data\heartbeat.log -Wait`).

## Now / Next

- [x] **Responsive audit & fixes** — CLOSED (2026-11-21, post-FS-6c sweep): headless chromium
      sweep 4 pages × 10 sizes (320/375/540/768/850/1024/1180/1280/1440/1920) = **40/40 clean**
      (0 horizontal overflow, 0 console errors, 0 failed requests) + screenshot audit at
      320/850/1024/1920 across all pages. Root cause was the FS-8 `.chart-wrap` flex→grid fix.
      Sweeper: `uv run python` + playwright (chromium installed in venv 2026-11-21).
- [x] **Commit the web port** — LANDED (branch `feature/play-and-local-overhaul`, conventional commits; PR → main pending push):
      1. `chore!: remove legacy React client`
      2. `build: add python packaging and refresh ignore rules` (pyproject.toml, uv.lock, .gitignore)
      3. `feat(web): sepia-tarot Svelte client, 1:1 port of approved mock` (web/, incl. mock.css port)
      4. `docs: update upgrade plan and agent runbooks` (docs/UPGRADE_PLAN.md stack + §14, .opencode/agents/*)
      5. `ci: rewrite workflow for web client and drop Vercel-era checks`
- [x] **Rewrite CI** — DONE (was: builds the deleted `client/` and health-checks the
      old Vercel site — currently guaranteed red). New: web `npm ci && npm run build && npm run check`,
      Python `ruff check` + `pytest` (once tests exist), later `cargo test` for the Rust crate.

## Review-loop harvest (2026-11-21 functional sweep — API/WS/UI drive)

Phase B of the standing review loop: 34 API/WS checks + 10 UI-drive checks all pass (games
list/PGN/metrics/checkpoints, move/undo/resign incl. promotion-to-queen, illegal+404+429 paths,
WS subscribe snapshots, invalid/unsupported rejects, live position fan-out, per-topic seq
monotonicity, restart-persistence probe). Zero console errors, zero HTTP ≥400. Findings:

- [x] **Restore active play sessions on boot** — VERIFIED FIXED (2026-11-21 18:49 deploy):
      the pre-deploy game `5a01dfddf3a2` rehydrated after restart with full 6-ply state.
      (Original defect: games+moves persisted to SQLite but `get_session` was memory-only —
      any restart 404'd in-progress games.)
- [ ] **Polish — unify archive game id field.** REST `/api/games` items use `id`, while the
      client's `GameArchiveEntry` (web/src/lib/api/http.ts) and the WS `lobby` payload use
      `game_id`. Benign today (UI only consumes arena entries via `run_id`) but a latent trap;
      align on one shape.
- [x] **Idea — undo after game over.** SERVER-SIDE LANDED (2026-11-21, `51edb43`): take-backs on
      mate/stalemate/resigned games (finishing ply pair reverts, resignations un-resign; abandoned
      stays 409). Client slice (button + re-render) in flight tonight.
- Note (not a defect): POST rate limit (20-token burst, 2/s refill, per IP) answers 429 with
      CORS headers — browsers are unaffected; script/API integrations must pace ~2 POST/s.
- Note: promotion verified via API (accepted; `=Q` in moves + PGN round-trip). The promo-picker
      UI path was browser-verified earlier by client-dev (WP-B) and isn't re-driven here only
      because reaching promotion through UI clicks needs a long manual game.

## Live-run harvest (2026-11-21, `second-light` — findings from the first real overnight run)

First real training run on the modernized pipeline. Findings from live observation,
full-page screenshots, and the U9 audit — state at scoring time:

- [x] **Promotion ladder works in production** — first promotion in project history
      (13:55: `ckpt-000128-0064` dethroned `ckpt-000004-0004` 0.750 ≥ 0.55), then six
      consecutive successful defenses; 8/8 correct gate verdicts. Closes the F-1 audit
      finding with a live demonstration, not just a test. **Gate 8 (19:45) was the first
      *decisive* gate**: candidate `ckpt-000512-0256` scored 0.250 (+0 -8 =8) — the
      champion is now measurably stronger than fresh weights, not merely draw-equivalent.
      Lineage Elo rose 793.68 → 801.97 on the decisive result.
- [x] **U9 Glicko-2 + SPRT** — LANDED (`d7d1bff`): rating error bars, honest
      draw-saturated SPRT behavior (all-draw = zero information = undecided), RD-capped
      promotion rule. Additive ledger format; activates on next launch; tonight's state
      file verified loadable through the new code (crash-restart safe).
- [x] **Watch: false "Training runs offline" during title matches** — FIXED (`01ac676`,
      server key `b39c722`): three-state panel (IDLE / TITLE MATCH / LIVE) now driven
      primarily by server-truth `gate_in_progress` with the quiet-window inference kept as
      a pre-deploy fallback; gate line quotes `last_journal_ts` age for zero-frame joins.
      Client slice `01ac676`, verified on production.
- [x] **Rating surfaces contradict each other** — FIXED (`b39c722`, deployed 18:49 and
      verified live): `elo_by_regime` now derives from ledger JSONL replay (agreement with
      the trainer by construction); periodic 60s idempotent backfill replaces boot-only;
      honest `elo: null` preserved through the v2→v3 arena migration (6 rows repaired
      800.0 → NULL). Verified on production: all 9 second-light checkpoints with recomputed
      values (champion 806.32, dethroned 792.0), smoke-regime fossils gone from the map.
      Canonical rating = trainer-owned lineage series (headline); per-checkpoint maps are
      dated secondary diagnostics.
- [ ] **200-ply cap auto-adjudicates draws** — `training/selfplay.py:1301-1304`,
      `:1555-1569`, `:514-516` force `1/2-1/2` on truncation. Games now hit the cap
      routinely as nets sharpen: teaches shuffle=draw to the value head (self-play targets)
      and zeroes SPRT information (arena draw rate). Morning fix (NOT mid-run): KataGo-style
      eval adjudication — both sides' final root values |v| > θ≈0.9 agreeing in sign → ±1,
      else draw; no extra NN calls.
- [ ] **Gate economics degrade with strength** — gates 1–5 ≈ 8–10 min, gate 6 21.6 min,
      gate 7 45.8 min, gate 8 41.3 min; game lengths doubled (35–173 → 127–200 plies) as
      blunders vanished. Pre-registered response **P-U9-4** (next run): 32 games × 100 plies
      (same ply budget; fresh-candidate RD 121.6→88.8) + `promote_rd_cap` 150→100.
      Sequential SPRT is enabled and proven inert at N≤32 — it becomes decisive only in big
      anchored sessions. Confirmed again at gate 8: 41 min of GPU for 16 games is the
      dominant per-hour cost of the whole run loop.
- [x] **"BEST STREAK: —" dead stat on Watch** — REMOVED (`01ac676`), verified gone on
      production (no dead numbers per the research standard).
- [x] **Arena results panel: fossils oldest-first** — FIXED (`01ac676`): newest-first with
      the pre-F-1 self-vs-self fossils kept visible under an honest SHOW ALL footnote;
      verified on production (22 matches, legend, AS OF stamp).
- [x] **Journal panel read as broken during self-play** — FIXED (`01ac676`): `log` frames
      only exist for iteration/arena lines (~1/45 min), so the empty diary now shows a live
      heartbeat (PRACTICE MOVES · ~2/S · LAST MOVE just now) and reverts to the written
      journal when diary lines arrive; backlog `replayed: true` frames are ignored honestly.
- [ ] **U6 multiprocess shards** — the remaining 3–4× throughput lever (66–77 games/h is
      honest but modest vs the 15.5k bench that didn't extrapolate). Bench-gated: needs the
      idle GPU after the run.
- [ ] **Gumbel A/B at gate quality** — 6.14× bench throughput is real; strength evidence is
      not (draw-saturated 0.50 h2h, see N2 in the ledger). Needs the GPU.
- [x] **Production crash loop (discovered live 18:0x)** — the running pre-v3 server threw
      `TypeError: float() argument ... not 'NoneType'` inside `elo_by_regime` on every
      metrics tick (caught per-key, so headline metrics served; the regime map degraded to
      `{}`). Root cause: honest `elo: null` rows (F-5) flowing into a float coercion.
      FIXED by the v3 work (`b39c722`); deployed 18:49, zero tracebacks since.
- [x] **Deploy lost in-progress games** — VERIFIED FIXED by a real deploy (not just a
      test): the game played on :8000 before the 18:49 restart (`5a01dfddf3a2`, 6 plies)
      rehydrated after boot with full state, `status: active`, and the new additive
      `reason` field. Closes the review-loop "restore active play sessions on boot" item.
- [x] **Fresh-load deaf window on production** — FIXED in two halves (`2aedcc7` + `c0d7e97`).
      Server: the hub had one shared send path, so a single ping-answering non-reading
      consumer parked the whole fan-out (proven: 11→1.8→0 fps with one parked reader while
      a fresh mid-wedge reader got zero live frames). `server/ws.py` now gives every
      subscriber a bounded queue (512) with one pump per connection; overflow drops only the
      slow consumer and closes its transport with code 1013 (bounded 5 s) so the client
      reconnects instead of hanging. Ledger replay + journal scans moved to
      `asyncio.to_thread`, off the event loop. 7 regression tests in `tests/test_ws_hub.py`.
      Client: `web/src/lib/api/ws.ts` watchdog — 10 s tick, `train` topic, 25 s stale
      threshold, 15 s refocus threshold, 2 s half-open grace, one reconnect owner; verified
      in real Chrome (29.8 s recovery, one reconnect, clean teardown). Second, independent
      cause of the false "IDLE" copy: `GATE_QUIET_MS` parsed as `0` because
      `Number(null) === 0` when the query param was absent; now falls back to 90 000 ms.
      Fresh Watch loads now show LIVE · CONNECTED · STREAMING with no false idle.
- [x] **Owner-requested: smooth move animation** — LANDED (`0e38547`, deployed): pieces
      glide 210 ms on provable single-ply deltas (same piece id, origin matches lastUci,
      type unchanged); everything else snaps (coalesced frames, fake deltas, promotions,
      flips). Castling glides king+rook only on the exact castle pattern. Human's own
      Play-page moves snap (no artificial lag). `prefers-reduced-motion` respected.
      16/16 harness checks; mid-glide screenshot on record.
- [x] **Owner-requested: UI redesign** — LANDED (`c0d7e97`, deployed). Apple-grade minimal
      system (frosted nav, soft elevation, pill controls, generous whitespace) recolored to
      a classical chess identity — warm ivory/ebony surfaces, walnut/oxblood single accent,
      brass hairlines only. Three themes (Classical Light, Classical Dark, Refined Tarot)
      with per-theme board palettes, `<html data-theme>` hooks, localStorage persistence,
      and a footer radiogroup switcher (no floating pill). Verified by a 24-shot matrix
      (4 views × 3 themes × mobile/desktop at 390/1440 px): 24/24, zero overflow, zero
      console errors, switcher `static` and inside the footer everywhere; footer control
      measured at 390 px with no label clipping. `svelte-check` 0/0, build clean.
- [x] **Classical themes left the About card empty** — FIXED (`503a6fb`, deployed). Hiding
      the tarot scene under `classical-*` (correct: it is tarot artwork) left a 280 × 420 px
      bordered box with only "0" and "THE FOOL". Classical now renders an engraved piece
      medallion — brass outer ring, hairline inner ring, ♞ glyph, rule beneath — on the ivory
      or ebony card field; Refined Tarot keeps the full scene (`display: none` for the
      medallion). Verified 6/6 (2 sizes × 3 themes): medallion inside the card at 164 px
      desktop / 119 px mobile, zero overflow, zero console errors.
- [x] **Theme switcher keyboard semantics** — VERIFIED (Playwright, deployed bundle):
      exactly one tab stop (roving tabindex), ArrowLeft/Right/Up/Down cycle with wrap, Home
      and End jump to the ends, `aria-checked` and `<html data-theme>` move together, focus
      follows the selection, 2 px `:focus-visible` ring present on every step, and the choice
      persists after reload via `fsg:settings`.
- [x] **`/watch` said "IDLE" during a running gate** — FIXED (`b4a7f6f`, deployed). The
      gate hint required a journal write within 120 s, but a gate is *defined* by the journal
      going silent (40–80 min), so `gate_in_progress` was structurally false in exactly the
      window it existed for; a page opened mid-gate showed LIVE GAMES · IDLE while a title
      match ran. Now: `trainer_alive` (cached 30 s psutil probe for `scripts/train.py`,
      run-id scoped, never raises) + an existing arena row + >180 s journal silence, exposed
      as an additive `trainer_alive` key. Verified against the real process table
      (stale journal → true, streaming → false) and end-to-end on an isolated `:8001`
      harness: TITLE MATCH at 1440/390 px, zero overflow, zero console errors; live `:8000`
      during self-play still reads 11 IN PLAY. 11 new tests; full suite 490 passed.
- [ ] **Journal header says "LIVE FEED" during a 40–80 min gate** (open, low priority). The
      panel is connected and holds backlog, so the label is true about the socket but reads
      as "new entries are arriving" while the diary is silent by design. Proposal: add the
      newest entry's relative age to the footer (`N LINES · LAST 15M AGO · FOLLOW ON`) or
      switch the label to a neutral quiet state. Constraint found while scoping:
      `JournalLine.time` renders `clockTime(msg.ts)`, which is the *server push* time
      (backlog lines show load time), so the age must come from the line's own embedded JSON
      `ts` when present and fall back to the arrival time only for plain lines. Do not change
      the state machine without the same screenshot proof used above.

## Optimization bench log (standing review loop, converged → optimization phase)

2026-11-21 re-bench (`scripts/bench_train.py`, tiny config, 3080, torch 2.15.0+cu132) vs the
FS-4 acceptance record — same ballpark, no config change to adopt, p32 still the best point:

| Metric | Recorded (FS-4, `a5ba985`) | Re-bench | Δ |
|---|---|---|---|
| sims/sec p1 → p32 | 92 → 808 (×8.8) | 66.6 → 655.5 (×9.84) | −19% @p32 |
| games/hour p32 | 16.8k | 14.7k | −12% |
| NN batch-256 latency | 1.49 ms | 2.11 ms | +42% |
| journal streaming A/B @p16 | −0.9% (on faster) | +10.7% | noisier |

- [ ] **Next — re-bench on a verified-idle GPU.** Every number above is 10–25% below the FS-4
      record and the streaming A/B flipped sign (−0.9% → +10.7% @p16); the 2026-11-21 desktop
      session has browser/IDE GPU load, so this reads as contention, not regression. Pin a clean
      protocol before FS-10: close desktop apps (or bench headless), 3 runs, report median.
- [ ] **Next — wire `gambit_core` into the MCTS tree step (§5 M3, ≥3× e2e gate).** FS-7 proved
      9–11× on the isolated tree-step CPU slice but the hot path still uses python-chess; at
      p32 the CPU movegen side is the next throughput lever before the first real run.

## Work packages (per docs/UPGRADE_PLAN.md)

- [x] **WP-A — Backend**: FastAPI + WebSocket + SQLite. **LANDED** — slice 1 (`9a9c1d9`) + slice 2
      (`2e12f19`): play/new·move·undo·resign, games archive + PGN, metrics, admin-gated train stubs,
      /ws hub (monotonic seq, lobby/train/game topics), SQLite WAL, demo Fool engine, Stockfish 19
      opponent (wandering/curious/enlightened skill ladder, one UCI process per game, graceful
      lifecycle, degrades to Fool on engine crash), WS train telemetry (10s, idle w/o subscribers).
      Live cross-slice check: SF turn 0.33s, spontaneous WS push verified. Slice-3 queue: TTL reaper.
- [x] **WP-B — Client wiring**: **LANDED** (`258e84d`): typed REST + WS clients (seq counter,
      reconnect backoff, auto-resubscribe), Play live mode with offline demo fallback
      (OFFLINE · DEMO chip), Watch live metrics over WS with illustrative fallback, promotion
      duplicate-key fix in Board.svelte. Browser-verified headless: 229 API calls all 200 —
      ~30-move live game incl. promotion via picker, undo, resign, as-black with opener, reconnect.
      svelte-check 0 errors.
- [ ] **WP-C — Training**: self-play pipeline on the RTX 3080 (torch 2.15 cu132 pinned in pyproject),
      checkpoints to HF Hub, resumable runs, metrics emitted to backend/WS.
      **Arena gating per §5.1 is binding**: checkpoint ladder 5/10/15/20 min wall-clock, each checkpoint
      arenas the champion at reduced sims, promotion ≥55%, arena games persisted `kind='arena'`,
      Elo ledger → `/api/metrics` + WS `train` topic.
      **Regime matrix per §5.2 is binding**: `scratch` / `sf-games` / `sf-distill` / `hybrid` / `finetune`,
      per-regime lineage (`runs/` + SQLite `runs` table + HF per-regime repos), cross-regime round-robin
      arena on one ledger.
      **Slice 1 LANDED** (`3e3b925`): 29-plane encoder (73×64 policy, underpromotion planes),
      GambitNet v2 (TINY 81k / SMALL / BASE), MCTS v2 (PUCT Q=−child.value_mean + Dirichlet),
      §10 bugs fixed with failing-then-passing proof (terminal sign, instant resign, promotion
      policy; mate-in-1 found at 96 sims), pipeline + `scripts/train.py` + `scripts/bench_train.py`,
      108 new tests. Bench (3080, TINY): NN batch-256 **1.49 ms**, train step 4.77 ms, ~10.6k games/h est.
      **Slice 2 next**: sf-* data providers (`NotImplementedError` stubs ready), queued GPU evaluator,
      SQLite arena backfill.
- [ ] **WP-D — Rust `gambit_core`**: fast movegen + perft harness via PyO3; replaces chess.js/chess
      hot paths for self-play speed.
- [ ] **Deploy/hosting**: host the site so the user + friends can play (replace dead Vercel flow);
      reverse proxy + backend service; decide box (local machine vs VPS).

## Finish-line plan (2026-11-21 · subagent-optimized · supersedes the WP list below for execution order)

**Definition of done:** a neural opponent trained by the §5.1 arena ladder on the 3080, playable in
the browser as opponent `nn` with live Elo on Watch, all five §5.2 regimes trainable, Rust hot path
benched, site hosted for friends. Ordered by impact; each slice has an acceptance gate.

| ID | Slice | Owner (file ownership — strict) | Acceptance gate |
|---|---|---|---|
| FS-1 | ✅ **LANDED (`04e40b7`)** — Opponent `nn` — `ModelServer` singleton loading `runs/<regime>/champion.json` → `GambitNet` + state_dict (device auto cuda>cpu, mtime reload); reply via `MCTSSearch` (sims: wandering 32 / curious 96 / enlightened 256), masked policy, async `to_thread` + per-session lock mirroring the stockfish path; `create_game(opponent="nn")` → 503 "no trained model yet" when no champion exists | backend-dev → `server/**`, new `tests/test_{api,ws}_*.py` | 53 scoped tests green incl. no-checkpoint-503 + full-turn tests; NN move **450 ms** at curious (CUDA TINY, pre-warmed) |
| FS-2 | ✅ **LANDED (`04e40b7`)** — Arena ledger in SQLite — new `arena_games` table (run_id, regime, ckpt, opponent, games, wins, draws, elo, ts), idempotent startup backfill from `data/arena.jsonl`, `/api/games?kind=arena`, metrics gains per-regime Elo map | backend-dev | double-boot backfill creates no dupes (UNIQUE(ckpt,ts) + INSERT OR IGNORE); tests |
| FS-3 | ✅ **LANDED (`a5ba985`)** — **sf-* + finetune data providers** — path chain fixed (env → `tools/stockfish.exe` → PATH); `sf-games` (mixed vs SF skill 2→12), `sf-distill` (policy ← SF move, value ← SF eval), `hybrid` (distill warm-start → scratch chain), `finetune` (champion/HF id/path init) | training-dev → `training/**`, `scripts/train*.py`, `bench_train.py`, new `tests/test_training_*.py` | each regime `collect()` returns examples; smokes ~12 s each (≪3 min); 110 training-scoped tests green |
| FS-4 | ✅ **LANDED (`a5ba985`)** — Queued GPU evaluator + parallel self-play — `QueuedNNEvaluator` (≤256 batch / 4 ms window / Future fan-out), `parallel_games` 1–32, bench wired | training-dev | **sims/sec ×8.8** at p32 (92→808), games/h 2.4k→**16.8k** (×7.0); p8 reproduces the recorded slice-1 baseline; queue correctness tests green |
| FS-5 | ✅ **LANDED (`a5ba985`)** — Resumable runs + HF publish — model+optimizer+buffer+3 RNG streams+counters persisted per checkpoint; `--resume [RUN_ID]`; strict drift refusal; HF per-regime upload, no-op without `HF_TOKEN` | training-dev | CPU kill/resume reproduces fresh-run loss to 1e-5 (**found+fixed a real RNG-threading bug** — test failed before, passes after); mocked-upload tests |
| FS-6 | ✅ **LANDED (`04e40b7` + `a5ba985`)** — Training journal on WS — writer appends structured iteration/arena events to `data/train_log.jsonl`; server tails it (≤50 backlog on subscribe, 2s push); verified live in the browser | training-dev (writer) + backend-dev (tailer) | WS client receives live journal frames ✓ (seen rendering on Watch); reader+writer tests green |
| FS-7 | ✅ **LANDED (`f982dd5`)** — Rust `gambit_core` — PyO3 crate (chess 3.2.0 core, zero unsafe): bitboard movegen + perft d1–5 exact (20/400/8902/197281/4865609), batch encoder **bit-exact** vs `training/encoder.py` (3,125-position differential fuzz, zero mismatches), legal-mask gen; bench vs python-chess recorded | rust-dev → `gambit_core/**`, `Cargo.toml`, crate lines of `pyproject.toml`/`uv.lock` | cargo test 16 ✓; pytest 35 ✓; perft exact ✓; encoder bit-exact ✓; **9.0–11.1×** tree-step CPU slice (≥3× gate cleared). NOT wired into hot path (§5 M3 gate ≥3× e2e later) |
| FS-8 | ✅ **LANDED (`7fb1113`)** — Client: NN opponent + Watch journal + polish — Play gains "The Fool (NN)" (gated on `bestKnownElo()`, live EST. ELO card), Watch: WS journal (auto-follow, 200-line cap), arena ledger table, per-regime Elo leaderboard; keyboard roving-cursor a11y; responsive sweep 320–1920 = **36/36** (`.chart-wrap` flex→grid root-cause fix); unicode-glyph toggle persisted | client-dev → `web/**` | svelte-check 0 errors; build green (129 modules); browser stages 25/25 + 16/16 + 4/4 + 4/4 + 6/6 + 36/36, zero console errors |
| FS-9 | ✅ **CODE COMPLETE (`04e40b7` + `a7f2dff`)** — static single-origin serving (SPA fallback for deep links), TTL reaper (`FSG_GAME_TTL_MIN` 30), per-IP rate limit — **remaining: cloudflared tunnel + domain is USER-GATED** (needs the user's CF account; no worker will touch it) | backend-dev (code) + user (tunnel) | reaper test ✓; static mount + SPA-deep-link tests ✓; tunnel runbook pending the user gate |
| FS-10 | **First real training run** — night profile, scratch regime, ladder 5/10/15/20→every 20, arenas between bursts, Watch live | **USER-GATED** ("start training") | Elo ledger rows; champion promoted |

**Loop protocol:** workers never commit — the delegating loop integrates (scoped staging per the
ownership column, conventional commits, push feature branch). A 30-min orchestrator heartbeat
integrates finished slices (scoped verification first: pytest + ruff / svelte-check+build) and
spawns the next open slice's worker. Dirty tree from in-flight work = heartbeat skips. User gates:
FS-9 tunnel + FS-10 training start.

## Overnight parallel build — 2026-11-21 (user asleep, agents running)

Three workers on **disjoint file ownership**; they never commit — the orchestrator verifies and
commits each slice as it lands, then pushes + opens the PR:

- `backend-dev` → WP-A slice 2: owns `server/`, `scripts/serve.py`, new `tests/test_{api,ws}_*.py` — Stockfish opponent (env `FSG_STOCKFISH` → `tools/stockfish.exe` → 503), skill ladder per strength, WS train-topic telemetry every 10s.
- `client-dev` → WP-B slice 1: owns `web/` — WS client (seq + reconnect), REST client, Play live mode w/ offline fallback, Watch live metrics; verifies in browser on API :8001 / Vite :5173.
- `training-dev` → WP-C slice 1: owns `training/`, new `scripts/train*.py`/`scripts/bench_train.py`, new `tests/test_training_*.py` — encoder, ResNet v2, MCTS (§10 sign-bug regression), regime configs (§5.2), checkpoint ladder + arena skeleton (§5.1), JSONL arena ledger + `data/metrics.json` writer, CPU smoke run + bench.

**Integration queue (orchestrator, as each reports):**
- [x] Verify backend-dev: full pytest + ruff → commit `feat(backend): ...` (`2e12f19`)
- [x] Verify client-dev: `npm run check` + `npm run build` → commit `feat(web): ...` (`258e84d`)
- [x] Verify training-dev: pytest + ruff + smoke artifacts exist → commit `feat(training): ...` (`3e3b925`)
- [x] Cross-slice verify: 189/189 pytest, ruff clean, live boot — health / black-undo-noop /
      SF turn 0.33s / WS spontaneous push all PASS
- [x] §13 changelog rows + TODO checkboxes → push branch → `gh pr create` → report URL to user

## Client polish (post-port)

- [ ] Difficulty select → wire to real engine strength once backend exists (currently cosmetic).
- [ ] Opponent card ELO `—` → real number from backend.
- [ ] Consider unicode-glyph pieces option (mock look) vs Cburnett SVGs — user's call.
- [ ] Keyboard accessibility pass on board (arrow/enter movement), focus states review.
- [ ] Watch page: auto-follow live game when telemetry connects.

## Hygiene

## Ops backlog (2026-11-28, from the three-lens review)

- [ ] **1. Worker slot exhaustion must be loud.** `run_rust_workers.py` retires a
      slot after 10 consecutive failures with one stderr line; the supervisor
      stays alive, so the watchdog's process count still looks healthy while
      throughput halves. Fix: write `data/ALERT_FLEET`, exit non-zero when any
      slot exhausts, so the watchdog restarts the whole fleet.
- [ ] **2. Crash-loop backoff + alarm.** The watchdog restarts a dead trainer
      every 5 minutes forever, always exiting 0. Fix: persist a consecutive
      failure counter; after 3, stop restarting, write `data/ALERT_TRAINER`, and
      exit 1 so Task Scheduler shows red. Clear it when an iteration advances.
- [ ] **3. Session cache eviction.** `server/engine.py::_sessions` grows for the
      process lifetime (archived ids are rehydrated and never dropped; the lobby
      serialises every session). Fix: LRU/TTL cap, evict finished sessions.
- [ ] **4. `sf_data` plane-count mismatch.** `--profile night-v2 --regime
      sf-games` emits 29-plane rows into a 104-plane model and dies in
      `buffer.sample`. Fix: pick the encoder from `profile.model` / assert shape
      in `TrainingBuffer.add`.
- [ ] **5. `/api/health` must mean something.** It returns ok unconditionally;
      it is the watchdog's only web probe. Fix: check DB `SELECT 1`, champion
      availability, and free disk, and report degraded with reasons.
- [ ] **6. Per-route rate limits.** Moves and analysis share one 20-token bucket
      per IP, so an open analysis panel can 429 a player's move. Fix: separate
      buckets (`/play/*` vs `/analyze`), send `Retry-After`.
- [ ] **7. Elo provenance.** Play advertises the max Elo across ALL regimes as
      the opponent's rating; About infers "training active" from Elo presence;
      `win_rate` is a match SCORE labelled as a win rate. Fix: expose
      `{rating, source, checkpoint, as_of}` and render that.
- [ ] **8. Deploy truth.** CI type-checks/builds `web/` (Svelte) while
      `web/dist` holds the React bundle, and `web/dist` is gitignored - a clean
      clone serves no SPA. README still describes the Flask/SSE v1 server. Fix:
      one client, built in the deploy path; README rewritten to the FastAPI/WS
      stack.

- [x] **BLOCKER FOUND AND FIXED (2026-11-28): the gate scored White, not the
      candidate.** `Arena.match` counted `result == "1-0"` as a candidate win
      regardless of which colour the candidate played
      (`training/ladder.py:384-393`). With mirrored openings a stronger
      candidate wins as White ("1-0" -> "win") and as Black ("0-1" -> "loss"),
      so the score cancels to **exactly 0.500 for any consistent strength gap**.
      Consequences that were all artefacts of this bug: `ckpt-093504 vs
      ckpt-002016 = 16W-0D-16L` (that is "White won every game"), the
      "~1000 iterations produced no measurable strength gain" conclusion, the
      frozen champion, and the E2 deferral in `data/experiments_done.txt`.
      Fix: score from the candidate's colour + three regression tests
      (`tests/test_gate_scoring_colour.py`: mirrored double win must be 1.0, not
      0.5). The two Glicko SPRT tests that had encoded the bug were rewritten to
      script candidate-perspective outcomes.
      **Every strength number produced before this commit is void.**

- [x] **Corrected neutral benchmark (2026-11-27): the newer net IS better.**
      Rebuilt from decisive engine games with STRONG-SIDE-ONLY targets (565
      positions, 59W/425D/81L). Lower is better on every composite:
      champion 002016 -> latest 096960: policy_ce 3.749 -> 3.418, top1 0.9% ->
      1.6%, value_ce 1.765 -> 1.144, Brier 0.721 -> 0.684, score-MAE 0.209 ->
      0.187. (mean_p_true looks worse only because 75% of the positions are
      draws and the older net predicts draws more confidently - uninformative.)
      So the lineage did improve, by less than a 32-game head-to-head can
      resolve: E2 must use >=128 games, not 32.
- [x] **Generators: weak-side plies are masked, never taught (2026-11-27).**
      `gen_sf_labels.py` records ONLY the strong side's moves as policy targets
      (weak-side plies stay as masked rows so the schema and value targets
      survive). The 15 probe games generated before this fix were purged from
      the spool - they would have taught deliberate blunders.
- [x] **champion.json was missing and is restored (2026-11-27).**
      The play server had no champion pointer after the crash cascade, so the
      site had nothing to serve. `scripts/restore_champion.py` rewrites it from
      a checkpoint + the trainer's known state (tag/elo/glicko/model_config) in
      the exact `_save_champion` format.

- [x] **My "value head regressed" claim was an ARTIFACT (2026-11-27, corrected).**
      The neutral eval set was built from 3 depth-6 SF-vs-SF games: all 120
      positions have |SF eval| < 0.5, i.e. the target class is "draw" almost
      everywhere. A net that predicts draws confidently therefore wins on Brier,
      which is exactly what the OLD champion did (mean P(true) 0.73) while the
      newer net looked worse (0.36). It measured draw-bias, not value knowledge.
      **Lesson: an eval set needs balanced outcome classes** - the self-play set
      (593 W / 945 D / 510 L) is the usable one, and it says the latest
      checkpoint is better on BOTH heads (policy CE 0.925 vs 1.433, value CE
      2.15 vs 4.81) - with the self-referential caveat.
      Also fixed a genuine scorer bug found while investigating: the model's WDL
      index order is **0=win, 1=draw, 2=loss** (`trainer.wdl_targets`), but the
      scorer assumed the reverse, so `mean_p_true`/Brier/score-MAE read off the
      wrong class. Pinned by `test_value_class_order_is_win_draw_loss`.
- [ ] **Next neutral benchmark: use skill disparity, not parity.** `gen_sf_labels.py`
      now takes `--skill-black`; white 20 vs black 0 produces decisive games and
      positions with spread-out evals, which is what a value benchmark needs.
      Rebuild `eval_set_sf.npz` from those before trusting any cross-lineage
      value comparison.

- [x] **Frozen eval set replaces the live-buffer metric (2026-11-27, #227).**
      `training/eval_set.py` freezes 2048 positions from a checkpoint's replay
      buffer and scores every iteration against identical tensors with proper
      scoring rules (`policy_ce`, `policy_top1`, `value_ce`, **Brier**,
      **mean P(true)**, score MAE) - journaled as `kind=eval`. First read on the
      old lineage: champion 002016 policy_ce 1.433 / top1 2.3% vs latest 096960
      **0.925 / 15.0%**, i.e. the net fits its own distribution far better while
      the head-to-head says equal strength. Caveat: it is self-play-specific, so
      cross-lineage comparisons need a NEUTRAL set (below).
- [ ] **Stockfish-labelled data is wired but not yet mixed (2026-11-27).**
      `scripts/gen_sf_labels.py` plays SF-vs-SF from random openings and writes
      normal spool games (worker_id `sf`) whose policy is SF's move as a one-hot
      and whose value is SF's normalized eval - i.e. distillation from a stronger
      teacher, consumed by the existing drain with no pipeline change. Verified
      end to end against `tools/stockfish.exe`. Research A35: mix ~25% engine
      rows (50% hurts). Next: run ~40 games/day at depth 8-10 and watch
      `[EVAL]` + `[RUST-SPOOL]` mix; also use SF positions to build a NEUTRAL
      eval set so cross-checkpoint numbers stop being self-referential.

- [x] **The trainer silently restarted the lineage at iteration 0 (2026-11-27).**
      A transient state-load failure (2.2 GB state + 8 workers x 1.1 GB against a
      32 GB box with the C: pagefile capped at 4 GB -> `MemoryError` inside
      `torch.load`) made `load_latest_run_state` return None, and the pipeline
      treated None as "new run": it began again at iteration 0 and crashed.
      Fixed twice over: (1) the loader now retries, falls back to the NEXT-newest
      state, and raises instead of returning None when state files exist but
      none load; (2) a regression test pins both behaviours.
- [ ] **Windows commit charge is the binding constraint, not RAM.** The C:
      pagefile was capped at 1-4 GB while reclaiming disk; with 8 CUDA workers
      plus a 2 GB resume state the commit limit (34 GB) is hit and allocations
      fail (`OSError 1455`, `MemoryError`, OpenBLAS "memory allocation still
      failed"). Interim mitigation: fleet runs **4** workers (launcher is the
      source of truth, the watchdog parses it). Real fix needs admin: set
      C: 2-8 GB and D: 8-32 GB (`data/fix_pagefile.ps1`), then reboot. Until
      then never run pytest + bench + fleet concurrently.

- [x] **Gate re-enabled with a verified configuration (2026-11-27).** 32 games,
      96 sims, parallel=8, `sprt_early_stop=False` (SPRT silently forced the
      SEQUENTIAL path -> ~2 h gates), cadence 180 min. Verified end-to-end with
      `scripts/verify_gate.py`: 32 games complete and return a real MatchResult
      (`latest-093504 vs champion-002016: 16W-0D-16L, score 0.500`, 16.5 min
      with the fleet running). The gate now costs ~9% of wall clock instead of
      >50%.
- [x] **SF bench cannot rank checkpoints at this strength (2026-11-27).**
      `scripts/bench_sf.py` at 128 sims floored out: all three checkpoints lost
      0-8 to both `wandering` and `curious` (latest scraped one draw). At 128
      sims the bot is below the bench's resolution, so **head-to-head matches are
      the only usable discriminator**; the SF bench needs ~600 sims to be
      informative and is a slow way to get it.
- [ ] **No measurable improvement over ~900 iterations (2026-11-27).**
      `ckpt-093504` scored exactly 0.500 (16W-0D-16L) against the served
      champion `ckpt-002016`, with ZERO draws - two nets of indistinguishable
      strength. Combined with the CE/entropy drift this says the self-play loop
      has not been producing strength gains since the early iterations, which is
      the thing to fix (not the LR, and not the checkpoint choice).
      Next candidate causes, in order: (1) `--search-batch 8` wave targets
      (A100, being measured with `scripts/bench_batch_search.py`), (2) the net
      is too small for 600-sim self-play at this data volume (WP11), (3) replay
      sampling breadth (uniform over 100k rows).

- [ ] **SUSPECTED POLICY COLLAPSE, iterations ~440-474 (2026-11-25 23:30).**
      Evidence: policy_ce 0.79 -> 3.55 and target entropy 2.71 -> 2.99 over 30
      iterations at an EFFECTIVE LR of 2.5e-5 (base 1e-4, two schedule
      halvings), with the fleet verified in sync (workers playing 52320 while
      the pointer was 52320) and the spool drained. So it is not LR, not stale
      targets, not a backlog artifact. Rising target entropy = the search is
      producing flatter distributions, i.e. the classic self-reinforcing
      "weaker net -> flatter targets -> weaker net" loop - precisely what the
      ladder gate exists to catch, and it is disabled.
      **Do not keep tuning LR.** The decisive test is a strength bench
      (`scripts/bench_sf.py`) of `ckpt-002016` vs a recent checkpoint; if the
      recent one is not clearly better, roll the lineage back:
      pick a `ckpt-*` from the healthy window (CE ~2.1-2.5, entropy ~2.45, e.g.
      steps 28800-31300), write a fresh resume state from it (weights only,
      empty replay buffer, fresh optimizer) and restart - the spool refills the
      buffer within an hour at 600 games/hr.
      Secondary suspect from cycle 33 / A100: `--search-batch 8` wave search
      with virtual loss produces systematically weaker policy targets than
      sequential search; A/B it at fixed sims on identical seeds.

- [ ] **policy_ce tracks time-since-restart, not (only) the learning rate
      (2026-11-25 overnight).** Observed twice at 1e-3 and once at 3e-4: CE sits
      at 0.65-0.80 for the first ~3 iterations after a trainer restart, then
      climbs over ~30 iterations to a plateau of ~2.1-2.2 while target entropy
      falls 2.65 -> 2.37. The LR cut helped the transient but not the plateau,
      so the plateau is most likely a **distribution shift** (early batches
      still contain backlog games with softer targets; steady-state batches are
      the model's own sharpened output) rather than divergence. Do NOT keep
      tuning hyper-parameters blind on this metric: the next step is a real
      strength measurement (scripts/bench_sf.py on two checkpoints ~50
      iterations apart) before changing anything else.
- [ ] **Escalation 21:30 (2026-11-25): the plateau gave way to real drift.**
      By iteration 436 loss was 3.1-3.4, CE 2.7-3.0, and *target entropy rose*
      2.72 -> 2.81 - flatter search targets, i.e. the self-reinforcing "weaker
      net -> flatter targets -> weaker net" loop, not a distribution artifact.
      base_lr cut to 1e-4 (effective 2.5e-5 at iter 440 after two schedule
      halvings) and CE fell to 0.79 immediately. **Leading hypothesis for the
      root cause: `--search-batch 8` wave search with virtual loss produces
      systematically weaker policy targets than sequential search (cycle 33,
      A100), and that compounds over hundreds of iterations.** Test order when
      someone is watching: (1) bench the current checkpoint vs `ckpt-002016`,
      (2) A/B search_batch 1 vs 8 at fixed sims feeding identical seeds, (3)
      only then resume normal LR.

- [ ] **Gate is DISABLED on night-v2 (2026-11-25, unattended run).** Every gate
      attempt after the D: move failed: first ~2 h per gate (SPRT early-stop
      forced the sequential path, so `parallel=8` never applied), then stalling
      before the first `[GATE] progress` line and getting killed by the watchdog
      (each kill rolled back ~2 iterations). Since a 16-game gate cannot resolve
      55% anyway (~785 games needed per the research log), `markers_minutes` is
      now 1e6 = gate off, training uninterrupted, champion frozen at
      `ckpt-002016-0642`. **Re-enable** with a cheap parallel gate once someone
      can watch it: `arena=replace(..., games=32, parallel=8,
      sprt_early_stop=False)` and `markers_minutes=(90.0,)`. Suspect the stall
      is evaluator construction (8 torch/ONNX sessions) while the fleet holds
      the GPU — worth profiling `Arena.run` before trusting it again.

- [x] **Watchdog liveness was model-age based (2026-11-24, fixed).** A gate runs
      20–40 min without exporting ONNX, so "newest model > 25 min" restarted a
      healthy trainer mid-gate at 21:26 and rolled the run back three iterations
      (5568 -> 6144 discarded; durability checkpoint at 5568 limited the loss).
      Liveness is now "trainer burned > 2 CPU-seconds in 10 s", with a 30-min
      silent-log fallback — a gate is CPU-heavy, a hang is not.
- [x] **Fleet on stale reader code (2026-11-24).** Old workers parsed the new
      relative pointer (`model-N.onnx`) against the CWD, failed to load, kept an
      ancient in-memory model and tagged games with it; the staleness horizon
      then rejected those games (`0 games` iterations). Restarting the fleet onto
      the current code fixed it. Lesson: pointer-format changes need a fleet
      restart in the same window, not just a trainer restart.

- [ ] **Backend perf re-benchmarks** — slice-1 baseline (local, single client, uvicorn single worker):
      health 2.2 ms · play/new 27.9 ms · move 16–21 ms · games list 13.1 ms · PGN export 36.4 ms.
      Re-benchmark and record deltas after: (a) WS live feed wired (WP-B), (b) self-play telemetry
      streaming (WP-C), (c) 10 concurrent games. Targets: p95 move latency < 50 ms at 10 concurrent
      games; archive query < 100 ms at 10k games; zero WS message drops under load.

- [ ] **Backend slice 3 (queued)** — TTL reaper for abandoned still-active games (a stockfish process
      currently lives until app shutdown if its game is never finished); strength → real ELO once the
      model trains (WP-C).
- [ ] Remove `web/dist/` + stray build artifacts from working tree before commit (gitignored already).
- [x] Stockfish binary — SF 19 installed to gitignored `tools/stockfish.exe` (UCI verified). Legacy
      `training/stockfish_engine.py` still defaults `STOCKFISH_PATH` to a dead WSL path — WP-C adapts.
- [ ] Delete temp mock-server + extracted zip from `%TEMP%\opencode\fool-frontend` after mock retired.
- [ ] svelte-check clean run (`npm run check`) — add to CI once green.
- [ ] Rename session/docs references to old purple theme → sepia tarot (screenshots in plan doc).

## UI overhaul harvest (2026-11-22, `feature/ui-minimalist-overhaul` — 20-pass screenshot loop)

Defect ledger with full per-pass detail lives in `web-react/REVIEW_LOG.md` (passes 1–3+,
all read, fixes deployed to `web/dist` and verified on production each round).

- [ ] **Mobile nav strategy at ≤390px** — one cramped row (brand glyph + 5 routes + scheme
      toggle, ~12–13px type, sub-44px tap targets). Fits with zero overflow today; a
      menu/priority-nav is a feature decision, deliberately not made mid-overhaul.
- [ ] **Header vs page-container left edge at 390px** — hero/body content appears inset a
      few px differently than the header brand (needs a padding-token reconciliation).
- [ ] **Mantine `Badge`/micro-chips audit** — global `textTransform: none` now applied; any
      future chip that should be uppercase must be authored uppercase (mono mode chips are).
- [ ] **Watch: gate stat hint format** — currently `last result 0.500` (score); consider
      `0-16-0` W/D/L form to match the ledger rows.


## Findings 2026-11-23 (SF benchmark session)

| ID | Finding | Status |
|----|---------|--------|
| FB-1 | **Arena gate has an effective N of 2**: `play_match_game` is argmax-deterministic (no root noise, no opening variation) and colors alternate - a "16-game" match is the same two games repeated 8x each. The 0W/16D streaks and the 8W/8D promotion are structurally guaranteed; SPRT over duplicated games is meaningless. Fix: randomized (or book) openings per gate game, balanced across colors - makes SPRT legitimate and lets Elo move. | TODO (training-dev; pipeline change, takes effect next run) |
| FB-2 | **`champion.json` tag/path divergence**: the writer updates `checkpoint_path` on every save but `tag` only on promotion (currently tag `ckpt-001536-0768`, path -> `ckpt-001728-0864.pt`). The play server's "nn" opponent therefore plays the *newest* checkpoint, not the champion. Decide intended semantics; if "newest" is intentional, rename/document; if not, fix the writer. | TODO (training-dev) |
| FB-3 | **External SF axis landed**: `scripts/bench_sf.py` - champion vs server Stockfish presets (wandering/curious/enlightened), randomized seeded openings, argmax 128 sims (gate strength), results appended to `data/sf_bench.jsonl`. Baseline (ckpt-001536, 128 sims): 0-1-5 vs wandering, 0-1-11 vs curious, 0-2-10 vs enlightened (~4-8% score everywhere). Self-play ladder Elo (~814) is lineage-relative only; rerun the bench per promotion for the true strength curve. Bench openings are out-of-distribution for a start-position-only self-play run - consider a curated opening book for later runs. Wire into pipeline post-promotion when a restart is acceptable. | tool landed; pipeline wiring TODO |

## 10-persona review sweep — 2026-11-29 (open findings)

Full reports and the triage live in `docs/reviews/2026-11-29/`
(`00-TRIAGE.md` first). Counts: **11 blocker / 25 high / 18 medium / 7 low**
across RL correctness, durability, SRE, security, performance, measurement,
frontend, API contracts, test/QA, chess domain.

### P0 — changes what the next training run means

- [ ] **WDL target cut at `|v| > 0.5` makes every Stockfish value label "draw"**
      (`training/trainer.py:59-64`, `stockfish_engine.py:287`,
      `gen_sf_labels.py:138`; SF stores `cp/2000`). Distillation currently
      trains policy only — verified: `eval_set_sf.npz` values all in
      `[-0.032, 0.16]`. [report 01]
- [ ] **Gate statistics cannot resolve what they test**: 16 games at a 0.55
      threshold (6–36 % false positive), Elo delta ignores `games`
      (`ladder.py:276`, `:455`, `ledger.py:136`), and
      `scripts/promote_from_match.py:79,94` fabricates the champion's Elo/RD
      (`update_elo(champ, champ, …)`, `rd: 60.0`). Proposal in [report 06]:
      fixed-N 1200 vs a frozen anchor, paired bootstrap → ±20 Elo @95 %.
- [ ] **Claimed spool games are never re-drained** (`training/rust_workers.py:526`):
      renamed into `processed/` at claim, ingested minutes-to-hours later, so a
      trainer kill loses the batch. [report 02]
- [ ] **Health and watchdogs lie**: `/api/health` returns `{"ok": true}`
      unconditionally (`server/main.py:79-81`); `watchdog.ps1` has no mutex
      (`:6,71`) so a manual run can double-start trainer + fleet. [report 03]
- [ ] **Anonymous engine spawning**: `POST /api/play/new {"opponent":"stockfish"}`
      spawns one engine per request (`server/api/play.py:44-55`,
      `stockfish.py:115`); `/api/analyze` with `engines:["stockfish"]` parks
      unbounded default-executor threads on `_SF_LOCK` (`analyze.py:688-692`).
      [report 04]

### P1 — correctness and truth

- [ ] Eval set dilution: 1386/2048 frozen rows carry all-zero (PCR-masked)
      policies, so the `[EVAL]` series is ~0.32× low (`training/eval_set.py:118-123,151`). [01]
- [ ] MCTS re-expands a leaf picked twice in one wave (`gambit_core/src/mcts.rs:493-529`); the parity test compares batch-1 with batch-1. [01]
- [ ] `champion.json` and the EMA sidecar are written non-atomically (`pipeline.py:1631`, `:1243`); a torn write restarts Elo lineage or exports a stale shadow. [02]
- [ ] Session eviction is dead code (`server/engine.py:429` — filters `finished`, not `status`) and the lobby fanout ships every session (`ws.py:64-73`). [04]
- [ ] Deploy serves the stale React bundle from `web/dist`; the Svelte app is unreachable in prod (`server/main.py:85`, CI never publishes). [07]
- [ ] Watch grid renders 16 cells for `parallel_games: 32` (`data/metrics.json:67`, `WatchView.svelte:183/461`). [08]
- [ ] Live boards are not run-scoped; `game_end` drops `run_id`, so a trainer restart can render stale moves as IN PLAY (`journal.py:169-176`, `pipeline.py:858`). [08]
- [ ] ORT CUDA EP uses all defaults (no graph, no IoBinding) — modelled 40–65 % of iteration wall clock (`gambit_core/src/ort_eval.rs:262`). [05]
- [ ] The batch-1 decision is confounded by `virtual_loss=1.0`; re-measure at vl≈0.2 before keeping batch 1 forever (`mcts.rs:481`). [05]
- [ ] `is_game_over(claim_draw=True)` + `outcome()` assert on claimable threefold/fifty: session stays active, history rewinds a ply (`server/engine.py:151-154`). [10]
- [ ] Oldest-first history passed to a newest-first encoder in `scripts/export_onnx.py:54` and `warmstart_v2.py:97` (wrong order also baked into `tests/fixtures/onnx_parity_v2.npz`). [10]
- [ ] Vacuous tests: class order (`tests/test_eval_set_class_order.py:39`), gate colour (`test_gate_scoring_colour.py:40`), ladder scoring (`test_training_ladder.py:140`); the watchdog has no tests at all. [09]

### P2 — in the reports

Medium/low items (SF providers hard-coded to 29 planes vs the 104-plane
pipeline, `backup_run.ps1` reporting ok with zero files when E: is absent,
`ALERT_FLEET` written and read by nobody, legacy torch ONNX exporter
deprecation, mixed Elo number grouping, etc.) each have a file:line, a symptom
and a suggested fix in the corresponding report.

## UI overhaul + Stockfish Elo feed - 2026-12-17

- [x] Replaced the stark Swiss theme with a warm editorial design system: rounded cards,
      Fraunces display headings, cohesive light/dark palettes, responsive board/floor layout,
      polished controls/status pills/charts, and reliable pipeline cards (no viewport-gated opacity).
- [x] Play board: unified square grid + container-query piece sizing, pattern-backed empty state,
      clearer move table and banner layout.
- [x] Watch: board cards fit 4-up desktop / 2-up tablet / 1-up mobile; initial 12 live boards with
      "Show all" toggle so a 32-game burst does not create an endless phone page.
- [x] Training: dashboard card layout, deduped checkpoint list (registry repeats manifest
      generations), richer Elo chart area, added Stockfish external-rating panel.
- [x] Home: added Stockfish Elo metric card and Stockfish health check; hero/pipeline/brief redesign.
- [x] Backend: `GET /api/stockfish/elo` + additive `stockfish_elo` summary in `/api/metrics`
      (`server/stockfish_elo.py`; missing/malformed data returns explicit statuses, never raises).
- [x] `scripts/bench_sf.py --device {auto,cpu,cuda}` so calibration/bench can stay CPU-only while
      the trainer holds the GPU.
- [x] Quick CPU-only Stockfish bench vs champion recorded (24 sims, 8 games, 4 rungs): estimate
      1393 Elo (95% CI 927-1858) against calibration anchored at Stockfish max = 3400; artifacts in
      data/sf_bench.jsonl + data/sf_calibration.json. Run the full 128-sim CUDA benchmark when the
      trainer stops for a tighter confidence interval.
- [x] `/api/checkpoints` duplicate manifest generations collapsed by tag + mtime-keyed 30-minute
      cache (656 KB / 1.8 s -> 3.7 KB / ~4 ms).
