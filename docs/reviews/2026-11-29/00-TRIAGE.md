# 10-persona review sweep — 2026-11-29

Ten independent agents read the same tree through deliberately different lenses.
Each was read-only (no edits, no commits, no service changes) and wrote its own
report in this directory. Everything below is *their* evidence, not a re-run by
one reviewer, so where two personas disagree the individual reports are the
source of truth.

Reviewed tree: `main` after **#239** (eval-scorer shadowing) and **#240** (green
CI: ruff 0.17, clippy, `onnx` dep, journal rotation). Training was paused, so no
GPU contention and no live traffic was generated.

## Counts

| # | Persona | Blocker | High | Medium | Low |
|---|---|---|---|---|---|
| 01 | RL correctness | 1 | 2 | 2 | 1 |
| 02 | Durability / concurrency | 1 | 3 | 2 | 0 |
| 03 | SRE / on-call | 2 | 4 | 1 | 0 |
| 04 | Security / adversarial | 2 | 2 | 2 | 0 |
| 05 | Performance / GPU | 0 | 3 | 1 | 2 |
| 06 | Measurement science | 3 | 2 | 1 | 0 |
| 07 | Frontend (Svelte 5) | 1 | 2 | 2 | 1 |
| 08 | API contracts | 0 | 2 | 4 | 0 |
| 09 | Test / QA | 1 | 4 | 1 | 0 |
| 10 | Chess domain | 0 | 1 | 2 | 3 |
| | **total** | **11** | **25** | **18** | **7** |

## Read these four first

1. **The Stockfish distillation we just enabled is inert.**
   `training/trainer.py:59-64` builds WDL targets by hard-cutting at `|v| > 0.5`
   (i.e. `|cp| > 1000`), while the SF labels store `cp / 2000`. Every distilled
   value lands inside the "draw" band — measured in
   `runs/scratch/second-light-v2/eval_set_sf.npz`, values span only
   `[-0.032, 0.16]`. The rows now flowing into the buffer (tagged `98304`) teach
   the policy but give the value head nothing to distinguish.
   → report 01, and it changes what we should expect from the next head-to-head.

2. **No measurement regime here can answer "is it improving".** Three
   independent findings agree: the gate is 16 games with a 0.55 threshold
   (`training/ladder.py:276`), which makes a 6–36 % false-positive test at the
   two gates that actually promoted; Elo updates discard the number of games
   (`ladder.py:455`, `ledger.py:136`), so every gate is bounded to ±16 Elo no
   matter how lopsided it was; and `scripts/promote_from_match.py:79,94`
   manufactures the champion's rating (`update_elo(champ, champ, …)` forces
   expected = 0.5, `rd` is the literal 60.0). Report 06 proposes the concrete
   alternative: fixed-N 1200 games (600 colour-mirrored pairs) against a frozen
   anchor with a paired-bootstrap CI → ±20 Elo at 95 %, ≈10 GPU-hours at the
   measured 29.6 s/game.

3. **A killed trainer silently throws away games it already claimed.**
   `training/rust_workers.py:526` renames spool games into `processed/` when they
   are claimed, but they only reach the replay buffer (and the persisted state)
   minutes-to-hours later. Any kill — watchdog, OOM, one unparseable SAN — loses
   the whole batch, and nothing ever re-drains `processed/`.

4. **The site serves the old React bundle, not the Svelte app.**
   `server/main.py:85` serves `web/dist`, CI builds into it but never publishes,
   and `web/dist` is gitignored: `GET /` returns `<div id="root">` and
   `index-CjOiGXVu.js` (618 KB React). The Svelte build sits orphaned in
   `web/dist-svelte-backup/`. Every UI finding in report 07 is invisible in prod
   until this is fixed.

## Blockers

| Area | Where | What | Report |
|---|---|---|---|
| RL | `training/trainer.py:59-64`, `stockfish_engine.py:287`, `gen_sf_labels.py:138` | WDL cut at `|v|>0.5` nullifies SF distillation | 01 |
| Durability | `training/rust_workers.py:526` | claimed games are never re-drained after a kill | 02 |
| SRE | `server/main.py:79-81` | `/api/health` returns `{"ok": true}` unconditionally | 03 |
| SRE | `scripts/watchdog.ps1:6,71` | no mutex: a manual run overlapping the 5-min task double-starts trainer + fleet | 03 |
| Security | `server/api/play.py:44-55`, `stockfish.py:115` | anonymous `POST /api/play/new {"opponent":"stockfish"}` spawns an engine per request (no global cap/queue) | 04 |
| Security | `server/api/analyze.py:688-692` | `engines:["stockfish"]` parks unbounded default-executor threads on `_SF_LOCK`; admission control covers only the Fool | 04 |
| Frontend | `server/main.py:85`, `.github/workflows/ci.yml:31` | deploy serves stale React bundle; Svelte app never reaches users | 07 |
| Measurement | `training/ladder.py:276`, `:63-71` | 16-game gate at 0.55: 6–36 % false positives, RD guard cannot reject | 06 |
| Measurement | `training/ladder.py:455`, `ledger.py:136`, `pipeline.py:1351` | Elo delta ignores N; 64-0 and 1-0 both earn +16 | 06 |
| Measurement | `scripts/promote_from_match.py:79,94` | champion Elo/RD fabricated in the promotion path | 06 |
| QA | `tests/test_eval_set_class_order.py:39` | the class-order guard passes on the inverted mapping it documents | 09 |

## Highs (selected)

- **MCTS double expansion** (`gambit_core/src/mcts.rs:493-529`): a leaf selected
  twice in one wave is expanded inline and then re-expanded from the queue,
  duplicating its whole child list; the "batch parity" test compares batch-1
  with batch-1, so it is uncovered (01).
- **Eval set dilution** (`training/eval_set.py:118-123,151`): 1386 of 2048 frozen
  rows carry all-zero PCR-masked policies, so the logged `[EVAL]` series is
  ~0.32× diluted (01). This matters now that eval will finally run.
- **Champion writes are not atomic** (`training/pipeline.py:1631`, `:404`): a torn
  `champion.json` makes the next gate restart the Elo lineage at base 800 (02).
- **EMA shadow sidecar is unpaired and non-atomic** (`pipeline.py:1243` vs `:656`):
  after a mid-interval crash the exported/gated model is a stale blend or a
  re-initialised shadow (02).
- **Watchdog crash-loop counter resets on every traceback** (`watchdog.ps1:58-67`),
  and it kills on "silent 40 min + <2 CPU-s/10 s" while the gate is documented
  GPU-bound (`ladder.py:356`) — each false fire rolls back 2–3 iterations (03).
- **`ALERT_FLEET` is written and read by nobody** (`run_rust_workers.py:135`,
  `watchdog.ps1:112`); health is process-count only (03).
- **Session eviction is dead code** (`server/engine.py:429`): it filters
  `getattr(sess, "finished", False)` but `Session` has `status`, so the 200-entry
  cap never fires; `ws.py:64-73` then ships every session on every lobby fanout
  (04).
- **Live boards are not run-scoped** (`pipeline.py:858`, `journal.py:169-176` vs
  `WatchView.svelte:285-295`): a trainer restart reuses game ids and `run_id` is
  dropped from `game_end`, so stale moves can render as "IN PLAY" (08).
- **Watch grid is 16 cells for `parallel_games: 32`** (`data/metrics.json:67` vs
  `WatchView.svelte:183/461`): each cell alternates between two live games (08).
- **ORT CUDA EP uses all defaults** (`gambit_core/src/ort_eval.rs:262`): no CUDA
  graph, no IoBinding, per-call alloc/copy; the report models 40–65 % of
  iteration wall clock there (05).
- **The b1-vs-b8 verdict is confounded by `virtual_loss=1.0`**
  (`gambit_core/src/mcts.rs:481`): b8 measured 2.7× sims/s at equal sims, so the
  "flatter targets" conclusion should be re-tested at vl≈0.2 before it stays
  policy (05).
- **`is_game_over(claim_draw=True)` + `outcome()` assert** (`server/engine.py:151-154`):
  a claimable threefold/fifty leaves the session active and rewinds a ply on
  restart (10).
- **Oldest-first history into a newest-first API** (`scripts/export_onnx.py:54`,
  `scripts/warmstart_v2.py:97`): 8 planes differ; the wrong order is also baked
  into `tests/fixtures/onnx_parity_v2.npz` (10).

## Themes

1. **Measure before optimising.** Four personas independently found that the
   instrumentation lies: health, eval dilution, gate statistics, Elo provenance.
   Fix the instruments and the "is it improving" question becomes answerable;
   until then every optimisation claim is unfalsifiable.
2. **Fail-soft is the default failure mode here.** `[EVAL] scoring failed;
   continuing without it` ran for days. The spool discards claimed games. Health
   returns 200. The watchdog loops silently. Each is individually reasonable and
   together they hide everything.
3. **The write paths are less careful than the read paths.** State saves are
   atomic and reload-verified; `champion.json` and the EMA shadow are not.
4. **The exposure surface grew without a budget.** Engine spawning and NN work
   are reachable anonymously through the tunnel; quota exists for one route only.
5. **Tests pass on the bugs that matter.** Three vacuous assertions were found
   (class order, gate colour, ladder scoring), each guarding a bug that really
   escaped.

## Suggested order

1. **RL target scaling** (01 blocker) — one condition in `wdl_targets`/SF label
   path; without it the data we just started feeding is inert.
2. **Journal/CI + measurement prerequisites** — already landed; next: eval-set
   masking fix (01 high) so the `[EVAL]` series means something.
3. **Spool recovery** (02 blocker) — re-drain `processed/` before claiming, or
   claim-after-buffer-ingest.
4. **Security quotas** (04 blockers) — one engine budget shared by play and
   analyze; cheap and reversible.
5. **Deploy truth** (07 blocker) — build Svelte into `web/dist` in CI or serve
   from a built path; delete the React leftovers.
6. **Gate statistics** (06) — switch promotion to the fixed-N frozen-anchor
   regime before quoting any Elo.

## Verified clean (so absence of findings is auditable)

- Mover/terminal signs, negamax backup, WDL class order across trainer/model/
  ORT/ONNX, 29- and 104-plane history/parity, policy-mask in loss (01).
- Atomic state save + reload verification, watchdog log rotation, backup file
  selection (02, 03).
- SQL parameterisation, SPA path traversal, move/FEN validation, client XSS,
  secret handling, admin gate (04).
- Gate colour-perspective fix, and that the #239 shadowing fix leaves no local
  `score` binding (03).
- Castling, en-passant/FEN round-trip, promotion planes, mate/stalemate/
  insufficient material, 73/104-plane agreement, history ordering in the
  canonical encoder, Rust-vs-python-chess move order (0 mismatches over 7,199
  positions) (10).
- WS reconnect ownership, no duplicate subscriptions, 390 px layout (07).
