# Fool's Gambit — Technical Implementation Plan

Date: 2026-12-04
Status: active
Companion: [High-level execution plan](2026-12-04-high-level.md)
Source baseline: `9279386` and the 2026-12-04 read-only audit
Execution constraint: write and statically review code only
Runtime constraint: no project code, tests, builds, servers, or training were run

## How to use this document

Each task is a reviewable unit of work.
Task IDs are stable and should be referenced in commits and PRs.
"Tests to add" describes the required regression coverage.
It does not mean those tests have been executed.
Every task has an explicit rollback or containment strategy.
Priorities are P0 (correctness/security blocker), P1 (high), P2 (medium), P3 (polish).
File ownership is the default; cross-workstream edits require an integration note.

## Global invariants

- Never acknowledge a spool record before it is recoverable.
- Never publish a pointer to an unverified checkpoint.
- Never let a metric silently change its estimator.
- Never let a cache, queue, process pool, or socket set grow without a hard bound.
- Never mutate a game without a capability.
- Never let a client merge live state across trainer runs.
- Never let a test pass when the bug it names is present.
- Never claim runtime verification that was not performed.

## Phase 0 — Stop silent corruption and exposure

### TRN-001 — Soft WDL target distributions

Priority: P0
Owner: training
Files: `training/trainer.py`, `training/pipeline.py`, `tests/test_training_model.py`
Depends on: none

Problem:
`wdl_targets` hard-thresholds continuous values into classes.
Stockfish labels scaled as `cp / 2000` almost always become draws.
Soft-Z and tablebase values are also distorted.

Implementation:
1. Add a `wdl_distributions(values)` helper returning `(B, 3)` probabilities.
2. Use class order `[win, draw, loss]` everywhere.
3. For exact terminal values, return exact one-hot rows.
4. For continuous values, preserve expected score with a documented soft mapping.
5. Clamp out-of-range inputs before constructing probabilities.
6. Change `wdl_value_loss` to soft cross-entropy.
7. Keep `wdl_targets` as the hard-class compatibility/metric helper.
8. Update the pipeline to call the soft loss for WDL training.
9. Document the mapping in the module docstring and technical notes.

Tests to add:
- Exact `+1`, `0`, and `-1` values produce one-hot rows.
- Continuous `+0.5` and `-0.5` produce non-degenerate rows.
- Every distribution sums to one and stays non-negative.
- Expected score `p_win + 0.5 * p_draw` matches `(value + 1) / 2`.
- Soft loss is lower for the matching distribution than for an inverted one.

Acceptance:
- Stockfish-like values no longer collapse to a single class.
- Existing exact-result behavior remains compatible.
- The pipeline no longer trains WDL with hard-thresholded continuous labels.

Rollback:
- Keep the old hard-class helper available behind a compatibility flag.
- Revert the pipeline call site without removing the new helper.

### TRN-002 — Correct value accuracy and eval masking

Priority: P0
Owner: training
Files: `training/pipeline.py`, `training/eval_set.py`, `tests/test_health_metrics.py`,
`tests/test_eval_set.py`, `tests/test_eval_set_class_order.py`
Depends on: TRN-001

Problem:
`wdl_targets` returns a one-dimensional class tensor, but the pipeline calls
`argmax(dim=-1)`, producing a scalar that broadcasts across the batch.
Policy CE/top-1 also include PCR rows with all-zero policy targets.

Implementation:
1. Remove the erroneous `argmax` from the `value_acc` target path.
2. Add a mixed-class behavioral test for `value_acc`.
3. Persist a `policy_masks` array in frozen eval sets.
4. Default legacy eval sets to an all-ones mask.
5. Compute policy CE and top-1 only over rows with mask greater than zero.
6. Report `eval_policy_n` separately from `eval_n`.
7. Use the shared soft WDL distribution for value CE, Brier, and score MAE.
8. Replace the `round(1 - value)` class conversion.
9. Keep scalar-head metrics on their existing MSE path.
10. Add an eval-set hash and target-kind metadata.

Tests to add:
- A mixed batch cannot produce a scalar-broadcast accuracy value.
- A win-only model scores near one on win-only data.
- A win-only model scores near zero on loss-only data.
- Masked rows are excluded from policy denominators.
- Legacy eval sets without masks still load.
- Continuous values produce finite, ordered proper scores.

Acceptance:
- `value_acc` is a per-row comparison.
- Policy metrics report the number of contributing rows.
- Training and evaluation use the same target semantics.

Rollback:
- Keep reading legacy eval files.
- Gate soft evaluation behind the WDL value-head branch.

### TRN-003 — Isolate self-play RNG streams

Priority: P0
Owner: training
Files: `training/selfplay.py`, `training/pipeline.py`, `tests/test_training_mcts.py`,
`tests/test_training_resume.py`
Depends on: none

Problem:
PUCT Dirichlet noise uses global NumPy RNG even when a per-game generator is
provided. Parallel games interleave global draws, so seeded runs are not
reproducible.

Implementation:
1. Use the search instance's `_rng` for Dirichlet noise when present.
2. Preserve the legacy global stream only for explicitly unseeded compatibility.
3. Ensure fast-search construction receives an independent derived generator.
4. Keep cap randomization on its own documented stream.
5. Record RNG derivation metadata in run state.
6. Avoid changing move-selection RNG semantics in the same slice.

Tests to add:
- Two seeded searches produce identical root priors.
- Parallel and sequential collection produce the same per-game trajectories.
- Resume reproduces the next game's noise sequence.
- Unseeded construction still works without raising.

Acceptance:
- No v2 PUCT path calls `np.random.dirichlet` directly.
- Seeded parallel self-play is deterministic.

Rollback:
- Restore the global call behind a legacy compatibility flag.

### TRN-004 — Align capped-game and temperature semantics

Priority: P0
Owner: training
Files: `training/selfplay.py`, `training/pipeline.py`, `gambit_core/src/selfplay.rs`,
`tests/test_training_playout_cap.py`, `tests/test_gambit_core_selfplay.py`
Depends on: TRN-001

Problem:
Python labels ply-capped games as draws while Rust uses per-ply root values.
Rust can also label a final-ply mate as capped.
Python samples at temperature one for the whole game.

Implementation:
1. Add a `temperature_plies` profile field with a documented default.
2. Preserve full-game sampling only for smoke profiles.
3. Re-check terminal state after the Rust loop before assigning capped status.
4. Choose one censored-game target policy and implement it in both backends.
5. Record per-ply root values where required by that policy.
6. Record the policy name in run metadata.
7. Distinguish `game-over`, `max-plies`, and `censored` in logs.

Tests to add:
- A mate on the final allowed ply is decisive.
- Python and Rust produce the same terminal classification.
- Python and Rust produce the same capped-game target policy.
- Default profiles stop sampling after the configured ply count.
- Smoke profiles retain their intended short-game behavior.

Acceptance:
- Backend selection does not change the value task.
- Final-ply decisive games are never relabeled as censored.

Rollback:
- Keep the previous policy behind an explicit legacy profile option.

### TRN-005 — Two-phase spool claims

Priority: P0
Owner: training
Files: `training/rust_workers.py`, `training/pipeline.py`, `tests/test_rust_workers.py`,
`tests/test_training_resume.py`
Depends on: TRN-006

Problem:
Spool records move to `processed/` before replay state is durable.
A crash loses the claimed batch, and malformed SAN can abort a whole batch.

Implementation:
1. Add `inbox/claimed/` as the in-flight claim directory.
2. Move records from `inbox` to `claimed` atomically during collection.
3. Return claim identities alongside decoded records.
4. Quarantine malformed records individually into `rejected/`.
5. Persist claim identities in the atomic run-state payload.
6. After a verified state save, move committed claims to `processed/`.
7. On startup, reconcile claims named by the latest valid state.
8. Re-queue claims not named by any valid state.
9. Add claim age, recovery, commit, and rejection metrics.
10. Keep the old processed directory readable for compatibility.

Tests to add:
- Crash after claim but before state save re-drains the record.
- Crash after state save but before acknowledgement does not duplicate it.
- One malformed record does not reject valid neighbors.
- Stale claims are recovered with a warning.
- Processed records remain available for replay/debugging.

Acceptance:
- Every acknowledged game is represented in durable state.
- Every unacknowledged game is recoverable.
- Claim reconciliation is idempotent.

Rollback:
- Disable acknowledgement and recover all claims on startup.
- Preserve the existing processed directory format.

### TRN-006 — Resume fidelity for masks and EMA

Priority: P0
Owner: training
Files: `training/resume.py`, `training/pipeline.py`, `training/ema.py`,
`tests/test_training_resume.py`, `tests/test_ema.py`
Depends on: none

Problem:
The replay NPZ omits `policy_mask`.
EMA state is stored in an unpaired, non-atomic sidecar.
EMA is constructed before resume restoration.

Implementation:
1. Add a `policy_masks` array to the replay NPZ.
2. Restore masks into each example as `policy_mask`.
3. Default legacy blobs to mask one with a warning.
4. Add optional `ema_state` to `save_run_state`.
5. Add `ema_state` to the restored state object.
6. Construct EMA after model/optimizer restoration.
7. Load EMA only from the paired state payload.
8. Remove the unpaired sidecar write.
9. Keep a one-time legacy sidecar fallback with an explicit warning.
10. Verify state reloads without unlinking on transient memory errors.

Tests to add:
- A masked row survives save/restore with mask zero.
- An unmasked row survives with mask one.
- Legacy state without masks restores with a warning.
- EMA weights match the paired model step after resume.
- Missing EMA state does not silently load a newer sidecar.

Acceptance:
- PCR dynamics are unchanged by a restart.
- EMA and model state come from the same generation.

Rollback:
- Continue reading old state files.
- Disable EMA rather than loading an unpaired sidecar.

### TRN-007 — Atomic checkpoint and champion publication

Priority: P0
Owner: training
Files: `training/pipeline.py`, `tests/test_training_pipeline.py`,
`tests/test_training_gate_promotion.py`
Depends on: TRN-006

Problem:
Checkpoints are written directly to their final names.
`champion.json` uses a plain text write.
A torn pointer can restart lineage or reference a partial checkpoint.

Implementation:
1. Add an atomic binary-write helper for checkpoints.
2. Flush and `fsync` the temporary file before `os.replace`.
3. Reload-verify the checkpoint before publishing its pointer.
4. Add an atomic JSON-write helper for champion metadata.
5. Include checkpoint hash, tag, run ID, and model config in the pointer.
6. Refuse to overwrite a valid pointer with a mismatched tag/path pair.
7. Treat a present-but-corrupt champion as an explicit error.
8. Keep the previous valid pointer until the new one is complete.

Tests to add:
- A simulated checkpoint write failure leaves no final-name partial file.
- A simulated pointer failure preserves the previous pointer.
- A tag/path mismatch is rejected.
- A verified checkpoint can be loaded from the published pointer.

Acceptance:
- No reader observes a partially written checkpoint or pointer.
- Champion identity is internally consistent.

Rollback:
- Leave the previous pointer in place and skip promotion.

### TRN-008 — Byte-bounded spool retention

Priority: P1
Owner: training
Files: `training/rust_workers.py`, `training/pipeline.py`, `tests/test_rust_workers.py`
Depends on: TRN-005

Problem:
Processed retention keeps 20,000 files plus everything younger than 48 hours.
There is no byte ceiling, and the tree has exceeded 100 GB.

Implementation:
1. Add a `max_bytes` retention parameter with a conservative default.
2. Sort files newest-first and track cumulative bytes.
3. Preserve files inside both count and byte windows.
4. Delete oldest files even when recent if the byte ceiling is exceeded.
5. Never delete files in `claimed/` or `rejected/` through this policy.
6. Log files removed, bytes freed, and bytes remaining.
7. Expose retention metrics for health/alerting.

Tests to add:
- Count-only retention still works.
- Byte retention removes the oldest files first.
- Recent files are removed only when required by the byte ceiling.
- Claimed and rejected directories are untouched.

Acceptance:
- Processed spool size cannot exceed the configured ceiling after pruning.
- Retention behavior is deterministic.

Rollback:
- Set `max_bytes=0` to disable byte pruning while retaining count/time policy.

### MEAS-001 — Fixed-N frozen-anchor evaluation

Priority: P0
Owner: measurement
Files: `training/ladder.py`, `training/eval_set.py`, `scripts/promote_from_match.py`,
`tests/test_training_glicko.py`, `tests/test_two_stage_gate.py`
Depends on: TRN-001, TRN-002

Problem:
Small gates cannot resolve the strength differences they are used to promote.
Elo and promotion claims are therefore noisy and sometimes fabricated.

Implementation:
1. Define a frozen anchor checkpoint and a zero-point rating convention.
2. Add a fixed-N evaluation configuration with color-mirrored opening pairs.
3. Store per-game opening, pair, color, result, termination, and config.
4. Disable early stopping for rating-measurement runs.
5. Compute paired bootstrap confidence intervals.
6. Report estimate, interval, games, decisive games, and anchor identity.
7. Keep small gates as diagnostics, not rating claims.
8. Make the default N configurable but explicit in run metadata.

Tests to add:
- Every opening appears once per color.
- Aggregation is independent of completion order.
- A deterministic fixture yields a deterministic interval.
- Insufficient samples produce an inconclusive verdict.

Acceptance:
- No rating claim is emitted without sample count and interval.
- The anchor and evaluation configuration are reproducible.

Rollback:
- Keep the old gate path for diagnostics only.

### MEAS-002 — Match-size-aware Elo replay

Priority: P0
Owner: measurement
Files: `training/ladder.py`, `training/ledger.py`, `tests/test_training_ladder.py`,
`tests/test_training_ledger.py`, `tests/test_training_glicko.py`
Depends on: MEAS-001

Problem:
`update_elo` and `recompute_elos` apply one K-factor delta per match.
A 64-game sweep and a 1-game result have the same maximum movement.

Implementation:
1. Replace the match-level delta with a per-game sum.
2. Use `wins + 0.5 * draws - games * expected` as the score residual.
3. Keep the update symmetric between candidate and opponent.
4. Version the estimator in ledger/metrics metadata.
5. Exclude censored games from rating updates.
6. Update tests that encoded the old match-level formula.
7. Add a migration note that historical Elo values used a different estimator.

Tests to add:
- A 1-0 result and a 64-0 result produce different deltas.
- Equal-opponent draws remain neutral.
- Empty matches do not change ratings.
- Replay and direct update agree on the same fixture.

Acceptance:
- Match size affects the rating update.
- Historical and new estimator outputs are not silently mixed.

Rollback:
- Retain the old formula behind an explicitly named legacy estimator.

### MEAS-003 — Promotion floors and honest manual promotion

Priority: P0
Owner: measurement
Files: `training/ladder.py`, `scripts/promote_from_match.py`,
`tests/test_training_ladder.py`, `tests/test_training_gate_promotion.py`
Depends on: MEAS-001, MEAS-002

Problem:
Promotion can occur with too few games.
The manual promotion script calls `update_elo(champ, champ, ...)` and writes a
literal rating deviation, fabricating provenance.

Implementation:
1. Add configurable minimum total and decisive game floors.
2. Require the floors even when the threshold path is used.
3. Route manual promotion through the same decision function as the pipeline.
4. Require machine-readable match evidence with matching checkpoint hashes.
5. Remove literal RD values and self-opponent rating updates.
6. Record anchor, games, decisive games, estimator, and interval.
7. Refuse promotion when verification tooling reports failure.
8. Emit a journal event for every manual decision.

Tests to add:
- A high score with too few games holds.
- A high score with too few decisive games holds.
- Manual promotion uses the supplied match result.
- Mismatched checkpoint evidence is rejected.
- No literal RD appears in the output.

Acceptance:
- Every promotion has a reproducible evidence chain.
- Manual and automatic paths share one decision implementation.

Rollback:
- Disable manual promotion rather than bypassing provenance.

### MEAS-004 — Metrics provenance and availability

Priority: P1
Owner: measurement/backend
Files: `training/ledger.py`, `training/pipeline.py`, `server/api/train.py`,
`tests/test_training_journal.py`, `tests/test_api_train.py`
Depends on: MEAS-002, MEAS-003

Problem:
`metrics.json` is written by multiple components and ignores `None` updates.
The server returns a fully shaped zero-valued snapshot when the file is absent.

Implementation:
1. Define a single metrics writer owner.
2. Add `available`, `source`, `run_id`, `checkpoint`, and `updated_at` fields.
3. Support explicit null/retraction semantics.
4. Namespace live, replay-derived, and champion-claimed ratings.
5. Include estimator version and sample counts.
6. Return `available: false` when the metrics file is missing or unreadable.
7. Stop defaulting real counters to zero in the unavailable state.
8. Update clients to gate live labels on `available` and freshness.

Tests to add:
- Missing metrics produce an unavailable response.
- A null value retracts a stale value.
- Multiple writers cannot silently overwrite provenance.
- The served champion rating matches its checkpoint source.

Acceptance:
- A fresh install cannot look like a real zero-valued training run.
- Every rating identifies its estimator and source.

Rollback:
- Keep the old keys as additive compatibility fields.

## Phase 2 — Rust core, server, and client contracts

### RUST-001 — Prevent duplicate wave expansion

Priority: P0
Owner: Rust
Files: `gambit_core/src/mcts.rs`, `gambit_core/src/tree.rs`,
`tests/test_gambit_core_selfplay.py`
Depends on: none

Problem:
A leaf selected twice in one wave is expanded inline and remains queued.
The batch loop expands it again, appending duplicate children and wasting an
evaluation.

Implementation:
1. Detect a collision with an already queued leaf before inline expansion.
2. Remove the queued entry when handling the collision.
3. Evaluate the leaf once.
4. Back up both selection paths with the same leaf value.
5. Add a defensive guard against expanding an already expanded node.
6. Preserve deterministic ordering of the remaining wave entries.
7. Record collision counts in debug/test diagnostics.

Tests to add:
- A forced collision produces one child list per node.
- Batch size 1, 4, and 8 produce identical tree shapes on a deterministic stub.
- The evaluator call count matches the number of unique leaves.
- Visit counts and values remain finite after collisions.

Acceptance:
- No node is expanded twice in a wave.
- The old batch-1-versus-batch-1 test is replaced by real batch coverage.

Rollback:
- Force `batch_size=1` while retaining the collision regression test.

### RUST-002 — Validate FFI configuration and callback shapes

Priority: P0
Owner: Rust
Files: `gambit_core/src/lib.rs`, `gambit_core/src/mcts.rs`,
`tests/test_gambit_core.py`, `tests/test_gambit_core_selfplay.py`
Depends on: none

Problem:
Invalid Dirichlet parameters panic across PyO3 as `PanicException`.
Callback logits are accepted when longer than the documented shape.
Several size checks are debug-only.

Implementation:
1. Change `PySearchConfig::new` to return `PyResult<Self>`.
2. Require finite positive `dirichlet_alpha`.
3. Require finite `cpuct`, `virtual_loss`, and `fp_k` in documented ranges.
4. Require epsilon in `[0, 1]`.
5. Require positive simulation and batch counts.
6. Return `PyValueError` with the offending field name.
7. Require callback logits length exactly `n * POLICY_MOVES`.
8. Require values length exactly `n`.
9. Replace debug-only boundary checks with runtime errors.
10. Keep panic catching at the outer FFI boundary as a final defense.

Tests to add:
- Zero and negative alpha raise `ValueError`.
- NaN and infinite parameters are rejected.
- Extra and missing callback logits are rejected.
- Wrong value counts are rejected.
- Valid boundary values still construct successfully.

Acceptance:
- Invalid Python input cannot unwind through the extension as a panic.
- Callback shape errors identify the expected and actual sizes.

Rollback:
- Validate in the Python wrapper while retaining Rust-side checks.

### RUST-003 — Align rule edge cases

Priority: P1
Owner: Rust
Files: `gambit_core/src/position.rs`, `gambit_core/src/mcts.rs`,
`gambit_core/src/lib.rs`, `tests/test_gambit_core.py`
Depends on: RUST-002

Problem:
`Position::is_terminal` treats halfmove clock 100 as automatic game over.
Python-chess treats 100 as claimable and 150 as automatic.
Rust FEN parsing is stricter than the documented python-chess normalization.

Implementation:
1. Change automatic fifty-move handling to the 75-move/150-halfmove rule.
2. Keep claimable fifty-move logic in the claim-aware MCTS helper.
3. Add an explicit `is_claimable_fifty_move` helper if needed.
4. Document FEN strictness or normalize castling rights before parsing.
5. Validate halfmove and fullmove counters without overflow.
6. Ensure mate/stalemate precedence remains correct.
7. Add differential tests for clock boundaries and castling rights.

Tests to add:
- Clock 100 is not automatic game over.
- Clock 150 is automatic game over when legal moves exist.
- Claim-aware search still recognizes the 100-halfmove claim.
- Stale castling rights are either normalized or rejected with a clear error.
- Malformed counters return errors rather than wrapping.

Acceptance:
- Rust and Python agree on automatic versus claimable draw rules.
- FEN behavior matches its documentation.

Rollback:
- Document strict rejection and normalize in the Python caller.

### RUST-004 — Repair and enable ORT self-play tests

Priority: P0
Owner: Rust/CI
Files: `tests/test_gambit_core_selfplay.py`, `tests/test_rust_workers.py`,
`.github/workflows/ci.yml`, `scripts/export_onnx.py`
Depends on: RUST-001, RUST-002

Problem:
ORT tests search only `target/**/onnxruntime.dll`, so they skip in the normal
venv. When forced, they fail on the current example schema and soft-Z values.

Implementation:
1. Discover the venv ONNX Runtime DLL/SO/dylib as well as `target/`.
2. Honor `ORT_DYLIB_PATH` first.
3. Add `FSG_REQUIRE_ORT=1` to turn missing artifacts into failures.
4. Update expected example keys to include `policy_masked` and `root_value`.
5. Allow soft values for censored games.
6. Keep exact values for genuinely terminal games.
7. Regenerate the ONNX parity fixture with newest-first history.
8. Add a CI job that builds the extension with ONNX support.
9. Upload test artifacts on failure.

Tests to add:
- Missing ORT artifacts fail in required mode.
- The current example schema is accepted.
- Terminal games retain exact values.
- Censored games use the documented soft-target policy.
- The parity fixture matches the canonical encoder.

Acceptance:
- The primary Rust self-play path is exercised in CI.
- A skip cannot hide a contract failure.

Rollback:
- Keep the job optional until the fixture is regenerated, then make it required.

### RUST-005 — ORT session and inference optimization

Priority: P2
Owner: Rust
Files: `gambit_core/src/ort_eval.rs`, `gambit_core/src/lib.rs`,
`scripts/bench_selfplay_backends.py`
Depends on: RUST-004, PERF-001

Problem:
ORT sessions are created per game and use default execution-provider settings.
Per-call host copies and dynamic shapes may leave substantial performance unused.

Implementation:
1. Cache sessions by model path, hash, and execution-provider configuration.
2. Reload sessions only between games.
3. Configure bounded intra-op and inter-op thread pools.
4. Evaluate static-batch export variants for the selected search batch.
5. Add I/O binding for stable input/output shapes.
6. Evaluate CUDA graphs only after correctness is established.
7. Keep a dynamic-shape fallback.
8. Expose session reuse and fallback metrics.
9. Benchmark each option independently.

Tests to add:
- Reusing a session produces identical outputs.
- A changed model hash creates a new session.
- CPU fallback remains available.
- Static and dynamic paths agree within tolerance.

Acceptance:
- No per-game session construction remains in the hot path.
- Any adopted optimization has a measured before/after result.

Rollback:
- Disable graph/static modes by configuration and retain session caching.

### RUST-006 — Search batching and virtual-loss experiment

Priority: P2
Owner: Rust/measurement
Files: `gambit_core/src/mcts.rs`, `gambit_core/src/selfplay.rs`,
`scripts/bench_batch_search.py`, `scripts/bench_search_backends.py`
Depends on: RUST-001, RUST-004

Problem:
The batch-1 versus batch-8 quality verdict is confounded by virtual loss 1.0.
Batching may improve throughput while flattening policy targets.

Implementation:
1. Plumb virtual loss through the Rust self-play configuration.
2. Benchmark batch 1 and 8 at virtual loss 0.05, 0.2, and 0.5.
3. Hold model, openings, seeds, and simulation counts fixed.
4. Measure simulations/sec, games/hour, target entropy, and head-to-head score.
5. Use color-mirrored pairs for quality comparisons.
6. Record confidence intervals.
7. Adopt batching only if quality is not degraded beyond the agreed margin.

Tests to add:
- Configuration plumbing preserves the requested virtual loss.
- Fixed-seed runs are reproducible within each configuration.
- Benchmark output records all relevant parameters.

Acceptance:
- The selected batch/virtual-loss pair has both throughput and quality evidence.

Rollback:
- Keep batch 1 as the default.

### SRV-001 — Game mutation capabilities

Priority: P0
Owner: backend
Files: `server/engine.py`, `server/db.py`, `server/api/play.py`,
`server/api/games.py`, `server/ws.py`, `tests/test_api_play.py`,
`tests/test_api_hardening.py`
Depends on: SRV-007

Problem:
Game IDs are public and act as the only credential.
Anyone can move, undo, resign, or read private game state.

Implementation:
1. Generate a high-entropy per-game play token at creation.
2. Store only a hash of the token in SQLite.
3. Return the raw token once in the create-game response.
4. Require the token for move, undo, resign, private state, and PGN.
5. Require it for `game:{id}` WebSocket subscription.
6. Keep explicitly public arena/archive views separate.
7. Add token rotation on demand.
8. Use constant-time hash comparison.
9. Backfill tokens for legacy active games and expose a recovery path.
10. Update both clients to store and send the token.

Tests to add:
- Missing and wrong tokens are rejected.
- The raw token is not stored in SQLite.
- A valid token permits all mutation routes.
- Public watch endpoints do not expose the token.
- Legacy games receive a recoverable token path.

Acceptance:
- Knowing a game ID is insufficient to mutate the game.
- Token checks are consistent across HTTP and WebSocket routes.

Rollback:
- Disable public exposure and require an admin-issued token.

### SRV-002 — Global engine, analysis, and GPU admission

Priority: P0
Owner: backend
Files: `server/engine.py`, `server/stockfish.py`, `server/api/analyze.py`,
`server/model_server.py`, `server/config.py`, `tests/test_api_hardening.py`
Depends on: SRV-001

Problem:
Anonymous requests can create unbounded Stockfish processes and NN work.
Stockfish analysis bypasses the Fool admission semaphore and can exhaust the
shared default executor.

Implementation:
1. Add a global Stockfish process budget.
2. Add a per-client active-game budget.
3. Add a shared NN inference semaphore.
4. Reserve capacity before inserting a session or spawning an engine.
5. Return 503 with a retry hint when capacity is exhausted.
6. Add a dedicated bounded executor for analysis.
7. Apply admission to both Fool and Stockfish analysis.
8. Ensure engine spawn failures kill partially created processes.
9. Include champion identity in the analysis cache key.
10. Expose live process, queue, and rejection metrics.

Tests to add:
- Engine count never exceeds the configured budget.
- Analysis requests cannot exceed their executor budget.
- Failed configuration does not leak a child process.
- Champion changes invalidate cached analysis.
- Capacity errors are retryable and explicit.

Acceptance:
- Process, thread, and GPU work have hard upper bounds.
- Gameplay persistence is isolated from analysis executor starvation.

Rollback:
- Disable Stockfish/NN opponents and leave only the local Fool engine.

### SRV-003 — Working session eviction and bounded lobby

Priority: P1
Owner: backend
Files: `server/engine.py`, `server/ws.py`, `tests/test_api_hardening.py`,
`tests/test_ws.py`
Depends on: SRV-001

Problem:
Eviction checks a nonexistent `finished` attribute.
Finished sessions accumulate and are broadcast in the lobby.

Implementation:
1. Filter eviction candidates by `status == "finished"`.
2. Sort candidates by `last_activity`.
3. Enforce the cache cap on create, restore, and rehydrate paths.
4. Never evict an active game silently.
5. Return a capacity error when only active sessions remain.
6. Filter `lobby_state()` to active sessions.
7. Add a configurable finished-session retention count.
8. Log evictions and capacity rejections.

Tests to add:
- Finished sessions are evicted first.
- Active sessions are never silently dropped.
- Lobby payloads contain only active games.
- Restore and create paths enforce the same cap.

Acceptance:
- Session count and lobby size remain bounded.
- Eviction behavior is observable.

Rollback:
- Lower the active-game admission cap and disable archive rehydration.

### SRV-004 — Lock-consistent incremental persistence

Priority: P0
Owner: backend
Files: `server/engine.py`, `server/db.py`, `server/api/play.py`,
`server/reaper.py`, `tests/test_api_play.py`, `tests/test_ws.py`
Depends on: SRV-003

Problem:
Persistence snapshots are taken outside `session.lock`.
Every ply deletes and reinserts the full move history, making writes O(N²).

Implementation:
1. Add an immutable `PersistenceSnapshot` structure.
2. Capture board metadata, PGN, and move rows while holding `session.lock`.
3. Add engine methods that mutate and return a snapshot under one lock.
4. Persist snapshots in a worker thread.
5. Upsert the game header.
6. Append new move rows and truncate only rows removed by undo.
7. Track a per-session persistence version.
8. Reject stale snapshots so an older write cannot overwrite a newer one.
9. Keep PGN generation outside the DB transaction.
10. Preserve restart rehydration behavior.

Tests to add:
- Two concurrent move requests cannot persist a torn snapshot.
- A move appends one row rather than rewriting all rows.
- Undo truncates exactly the removed plies.
- A stale snapshot is rejected.
- Rehydration matches the final in-memory state.

Acceptance:
- Persistence work per move is bounded by the new ply count.
- SQLite and memory agree after concurrent requests.

Rollback:
- Serialize all mutations per game with a coarser lock and retain full writes.

### SRV-005 — Claimable-draw correctness

Priority: P0
Owner: backend
Files: `server/engine.py`, `tests/test_api_play.py`, `tests/test_engine.py`
Depends on: SRV-004

Problem:
`_finish_if_over` probes with `claim_draw=True` but calls `outcome()` without it.
On claimable threefold/fifty-move positions, `outcome()` can be `None`, causing
an assertion after the board has advanced.

Implementation:
1. Call `outcome(claim_draw=True)` in the finish path.
2. Handle a `None` outcome defensively without asserting.
3. Document that casual games auto-adjudicate claimable draws.
4. Ensure every terminal path persists before broadcasting.
5. Ensure the opponent turn does not silently no-op on a claimable board.
6. Add a shared terminal-state helper for consistency.

Tests to add:
- Knight-shuffle threefold repetition finishes as a draw.
- Fifty-move claimable positions finish as draws.
- The finishing move is persisted before the response.
- Restart does not rewind a finished claimable game.
- No assertion or 500 is emitted.

Acceptance:
- Claimable draws follow one explicit policy.
- Memory and SQLite remain consistent.

Rollback:
- Disable automatic claim adjudication and require an explicit claim route.

### SRV-006 — WebSocket ordering, sequence, and run identity

Priority: P0
Owner: backend
Files: `server/ws.py`, `server/journal.py`, `server/telemetry.py`,
`tests/test_ws.py`, `tests/test_ws_hub.py`, `tests/test_ws_journal.py`
Depends on: SRV-004

Problem:
Subscribe registers the pump before the initial snapshot, so live frames can
arrive first. Failed game subscriptions remain registered. `game_end` drops
`run_id`, `last_seq` is ignored, and sequence counters reset when the last
subscriber leaves.

Implementation:
1. Validate game/topic existence before registration.
2. Build the initial snapshot before exposing the subscriber to live fan-out.
3. Add a hub method that registers and enqueues the snapshot atomically.
4. Start the pump only after the snapshot is queued.
5. Unsubscribe on validation failure.
6. Catch malformed JSON and keep the socket protocol well-defined.
7. Include `run_id` in `game_end` payloads.
8. Preserve sequence counters across empty-topic periods.
9. Honor `last_seq` with an explicit snapshot-resync response.
10. Keep strong references to background drop tasks.
11. Route error frames through the ordered queue when a subscription exists.

Tests to add:
- Snapshot is always the first frame.
- A failed game subscription leaves no hub entry.
- Malformed JSON does not produce a traceback.
- `game_end` carries the correct run ID.
- Sequence numbers do not reset on reconnect.
- `last_seq` produces a documented resync response.
- Drop tasks are retained until completion.

Acceptance:
- Frame order is deterministic.
- Client state cannot merge games across runs.
- Sequence semantics match the documented contract.

Rollback:
- Disable resume claims and require clients to rebuild from snapshots.

### SRV-007 — Honest health and application lifecycle

Priority: P1
Owner: backend/platform
Files: `server/main.py`, `server/api/train.py`, `server/model_server.py`,
`server/db.py`, `scripts/watchdog.ps1`, `tests/test_health_metrics.py`
Depends on: MEAS-004

Problem:
`/api/health` always returns success.
Importing `server.main` creates the configured database.
`ModelServer.shutdown` tries to delete fields from a frozen dataclass.

Implementation:
1. Split process liveness from dependency readiness.
2. Add `/api/health/live` for process-only liveness.
3. Add `/api/health/ready` for DB, disk, champion, and bundle checks.
4. Keep `/api/health` as a documented composite.
5. Cache slow checks with short TTLs.
6. Return degraded reasons and appropriate status codes.
7. Remove `db.connect()` from `create_app()`.
8. Let lifespan or explicit setup own migration.
9. Fix model cleanup by dropping local references, not frozen fields.
10. Wait for in-flight model leases before releasing the champion.
11. Log cleanup failures at warning level.

Tests to add:
- Importing the app does not create a DB.
- Liveness succeeds without optional dependencies.
- Readiness reports each failed dependency.
- A missing champion degrades readiness without killing liveness.
- Shutdown releases the model reference and calls CUDA cleanup when applicable.

Acceptance:
- A broken dependency cannot produce an unconditional healthy response.
- Test collection has no production DB side effect.

Rollback:
- Keep liveness for the watchdog and expose readiness only to operators.

### SRV-008 — Route-aware quotas and network exposure

Priority: P0
Owner: backend/platform
Files: `server/ratelimit.py`, `server/ws.py`, `server/main.py`,
`scripts/launch_web.cmd`, `server/config.py`, `tests/test_api_hardening.py`
Depends on: SRV-001, SRV-002

Problem:
The rate-limit map can exceed its nominal cap when buckets are non-full.
WebSockets have no connection/topic/frame limits.
The launcher binds all interfaces by default.

Implementation:
1. Add separate buckets for game creation, moves, analysis, and GETs.
2. Enforce a hard bucket-map cap with oldest/LRU eviction.
3. Add `Retry-After` to 429 responses.
4. Add per-IP and global WebSocket connection caps.
5. Add per-socket topic and inbound-frame size caps.
6. Add an Origin allowlist for browser clients.
7. Bind launchers to loopback unless `--lan` is explicit.
8. Disable credentialed CORS unless cookies are introduced.
9. Document trusted-proxy configuration for cloudflared.

Tests to add:
- The bucket map never exceeds its hard cap.
- 429 responses include `Retry-After`.
- Excess WS connections and topics are rejected.
- Oversized frames are rejected.
- Default launcher arguments use loopback.

Acceptance:
- Every public resource has a bounded admission path.
- LAN exposure requires an explicit operator choice.

Rollback:
- Disable WebSocket and external opponents while retaining local play.

### SRV-009 — Bounded journal I/O and rotation

Priority: P1
Owner: backend/training
Files: `training/journal.py`, `server/journal.py`, `server/telemetry.py`,
`server/ws.py`, `tests/test_training_journal.py`, `tests/test_ws_journal.py`
Depends on: SRV-006

Problem:
The training journal is append-only with no writer rotation.
Server tail reads can perform unbounded work on the event loop.

Implementation:
1. Add size-based writer rotation with a small retention count.
2. Reopen the writer after external rotation.
3. Bound bytes, lines, and events processed per server tick.
4. Move read/classify work off the event loop.
5. Keep cursor mutation loop-owned.
6. Combine latest timestamp and run-ID tail reads.
7. Separate durable aggregate events from high-volume live frames.
8. Expose rotation and truncation metrics.

Tests to add:
- Writer rotates at the configured size.
- Reader follows rotated files without duplication.
- A large delta is processed in bounded chunks.
- External truncation does not lose subsequent events.
- Event-loop blocking stays below the test threshold.

Acceptance:
- Journal disk usage is bounded.
- A slow disk cannot block all WebSocket fan-out indefinitely.

Rollback:
- Disable live-frame streaming while retaining aggregate journal writes.

### SRV-010 — Typed API and WebSocket contracts

Priority: P1
Owner: backend/client
Files: `server/journal.py`, `server/api/train.py`, `server/db.py`,
`web/src/lib/api/ws.ts`, `web-react/src/lib/api/ws.ts`,
`tests/test_ws_journal.py`, `tests/test_api_arena.py`
Depends on: SRV-006, MEAS-004

Problem:
Train events are JSON strings nested inside `message`.
Clients reparse untyped payloads, and field renames silently blank the UI.

Implementation:
1. Define versioned `iteration`, `eval`, and `gate` frame schemas.
2. Emit typed payloads instead of double-encoded JSON.
3. Add `schema_version` to each frame.
4. Type `sprt`, `losses`, masks, checkpoint, and provenance fields.
5. Align `plies`/`ply_count` across SQLite, JSON, and TypeScript.
6. Add `losses` to arena rows or derive it consistently in clients.
7. Add shared JSON fixtures consumed by Python and TypeScript tests.
8. Keep a compatibility parser for old journal lines.

Tests to add:
- Every emitted frame validates against its schema.
- Old journal lines still render through the compatibility parser.
- Client fixtures fail when required fields are removed.
- Arena rows have consistent W/D/L totals.

Acceptance:
- Contract drift is caught by tests rather than by blank UI panels.

Rollback:
- Keep the compatibility parser and emit both shapes temporarily.

## Phase 3 — Canonical frontend and operability

### WEB-001 — Select and enforce one canonical client

Priority: P0
Owner: client/platform
Files: `web/**`, `web-react/**`, `server/main.py`, `server/config.py`,
`.github/workflows/ci.yml`, `scripts/launch_web.cmd`, `docs/UPGRADE_PLAN.md`
Depends on: SRV-007

Problem:
Svelte is canonical in docs/CI, but `web/dist` is mutable and may contain either
client. React remains a maintained parallel implementation.

Implementation:
1. Record Svelte as the canonical production client.
2. Inventory React-only features, especially Analysis.
3. Port required features or explicitly defer them with owner approval.
4. Build Svelte into `web/dist` in the deployment path.
5. Emit a build manifest with commit, lockfile hash, and client marker.
6. Make the server reject or loudly degrade an unverified bundle.
7. Publish the exact tested artifact from CI.
8. Archive React after parity and remove it from the serving path.
9. Update docs and agent ownership.

Tests to add:
- A clean checkout builds the expected Svelte marker.
- A React bundle in `web/dist` is rejected by the manifest check.
- CI publishes and smoke-tests the same artifact.
- Required ported features have coverage.

Acceptance:
- One command produces the exact served SPA.
- There is no ambiguous client ownership.

Rollback:
- Keep React archived and restore its build job temporarily if a blocker appears.

### WEB-002 — Run-scoped 32-game live wall

Priority: P0
Owner: client
Files: `web/src/views/WatchView.svelte`, `web/src/lib/api/ws.ts`,
`web-react/src/lib/hooks/useWatchFeed.ts`, `server/journal.py`,
`tests/test_ws_journal.py`
Depends on: SRV-006, SRV-010

Problem:
Live slots are keyed only by game ID.
Trainer restarts reuse IDs and merge old/new state.
Svelte maps 32 games into 16 cells, causing collisions.

Implementation:
1. Key client slots by `(run_id, game_id)`.
2. Reset or prune slots when `run_id` changes.
3. Require matching run IDs for `game_end`.
4. Preserve `parallel_games` in normalized metrics.
5. Derive slot addressing from `parallel_games`, not viewport cell count.
6. Add pagination or a 32-cell layout for smaller screens.
7. Keep viewport sizing as presentation only.
8. Add a stale-run indicator.

Tests to add:
- A run change clears old slots.
- An old `game_end` cannot finish a new run's game.
- Thirty-two concurrent games map to thirty-two distinct slots.
- Reconnect preserves only the current run.

Acceptance:
- No live board merges data across runs.
- No two concurrent games share a logical slot.

Rollback:
- Show one featured game and disable the multi-game wall.

### WEB-003 — Ticker and honest freshness

Priority: P1
Owner: client
Files: `web/src/views/WatchView.svelte`, `web-react/src/lib/hooks/useWatchFeed.ts`,
`web-react/src/pages/Watch.tsx`, `server/api/train.py`
Depends on: WEB-002, MEAS-004

Problem:
Frequent `game_end` frames can re-arm the Svelte ticker before it fires.
A failed arena refresh replaces good data with sample/empty state.
Missing metrics can look like a real zero-valued run.

Implementation:
1. Start the ticker once and keep pruning reads untracked.
2. Separate interval ownership from data updates.
3. Preserve last-good arena data on refresh failure.
4. Add `stale` and `error` indicators.
5. Replace sample numeric fallbacks with em dashes.
6. Gate LIVE/ILLUSTRATIVE labels on `available` and freshness.
7. Decay throughput to zero when frames stop.
8. Clear slots on reconnect.

Tests to add:
- Rapid game-end frames do not starve the ticker.
- Failed refresh keeps the last good ledger.
- Missing metrics render unavailable, not zero.
- Stale throughput decays to zero.

Acceptance:
- Relative ages and TTL pruning continue under load.
- The UI never presents sample data as live telemetry.

Rollback:
- Disable auto-refresh and require manual refresh.

### WEB-004 — No accidental demo fallback

Priority: P1
Owner: client
Files: `web/src/lib/state/game.svelte.ts`, `web/src/views/PlayView.svelte`,
`web-react/src/lib/state/game.ts`, `web-react/src/pages/Play.tsx`,
`server/api/play.py`
Depends on: SRV-001, SRV-002

Problem:
Any API error starts a local demo game, including 429, 503, and validation errors.
The notice disappears after four seconds.

Implementation:
1. Restrict demo fallback to genuine network unavailability.
2. Keep `ApiError` in the selected mode.
3. Show a persistent inline error with retry.
4. Preserve the selected opponent and strength.
5. Expose NN capability directly from the server.
6. Do not infer capability from an Elo value.
7. Store active opponent/strength in the game store at creation.
8. Render thinking and result copy from the active game snapshot.

Tests to add:
- A 503 does not start a demo game.
- A 429 preserves the selected opponent.
- Network failure offers an explicit demo choice.
- Changing the dropdown mid-game does not relabel the active opponent.

Acceptance:
- Server errors cannot silently change the game mode.

Rollback:
- Disable demo mode entirely in production builds.

### WEB-005 — Accessible board semantics

Priority: P1
Owner: client
Files: `web/src/lib/components/Board.svelte`, `web/src/views/PlayView.svelte`,
`web-react/src/components/Board.tsx`, `web-react/src/pages/Play.tsx`
Depends on: WEB-001

Problem:
Squares and pieces expose button roles without tabindex or key handlers.
Cursor and selection changes are not announced.

Implementation:
1. Remove inert child button roles.
2. Keep one composite board semantic model.
3. Implement a roving tabindex or a single board-level cursor.
4. Add a visually hidden `aria-live` region.
5. Announce cursor, selection, legal destination, move, and check.
6. Ensure focus-visible styling meets contrast requirements.
7. Make React hint icons focusable buttons.
8. Add keyboard-only and axe checks.

Tests to add:
- Every interactive element is keyboard reachable.
- No inert button roles remain.
- Cursor and selection changes are announced.
- Board controls work at mobile and desktop sizes.

Acceptance:
- A keyboard-only user can play a complete game.
- Screen-reader users receive meaningful state changes.

Rollback:
- Provide an accessible move-input fallback.

### WEB-006 — React compatibility or retirement fixes

Priority: P1
Owner: client
Files: `web-react/src/lib/api/ws.ts`, `web-react/src/lib/hooks/useSocket.ts`,
`web-react/src/lib/hooks/useWatchFeed.ts`, `web-react/src/pages/Watch.tsx`,
`server/ws.py`
Depends on: WEB-001, SRV-006

Problem:
React sends an unsupported `unsubscribe` message and never stops the singleton
socket. Arena badges read a nonexistent `promoted` field and always say "Held."

Implementation:
1. Add ref-counted topic subscriptions.
2. Implement server-side unsubscribe.
3. Stop the singleton when the last consumer unmounts.
4. Use run-scoped live slots.
5. Align arena losses, checkpoint, Glicko, and promotion types.
6. Replace max-over-regimes Elo with served-champion provenance.
7. Freeze new React features once Svelte is canonical.
8. Remove React after the parity checklist is complete.

Tests to add:
- One component cannot unsubscribe another component's topic.
- The socket stops after the last consumer unmounts.
- Promotion badges reflect server data.
- React and Svelte agree on arena W/D/L.

Acceptance:
- React does not leak subscriptions or misreport promotions while it remains.

Rollback:
- Remove React from the served path immediately.

### WEB-007 — Svelte presentation correctness

Priority: P2
Owner: client
Files: `web/src/views/WatchView.svelte`, `web/src/views/PlayView.svelte`,
`web/src/lib/components/MoveScroll.svelte`, `web/src/lib/api/http.ts`
Depends on: WEB-002, SRV-010

Problem:
Svelte arena rows omit losses.
External board coordinates ignore orientation.
Move history does not follow the latest move.

Implementation:
1. Derive losses as `games - wins - draws`.
2. Render coordinates from the active orientation.
3. Prefer coordinates inside the board component to avoid duplication.
4. Auto-scroll move history unless the user has scrolled up.
5. Centralize Elo and win-rate formatting.
6. Pin `win_rate` as a 0..1 fraction in the API contract.
7. Add exact formatting fixtures.

Tests to add:
- Black orientation reverses coordinates correctly.
- Historical arena rows show complete W/D/L.
- Long move lists follow the latest move.
- User scroll-up disables auto-follow until reset.

Acceptance:
- Board labels and arena summaries are internally consistent.

Rollback:
- Hide optional coordinates and auto-scroll behavior.

### WEB-008 — Frontend regression harness

Priority: P1
Owner: client/CI
Files: `web/package.json`, `web/src/**/*.test.ts`, `web/tests/**`,
`web-react/package.json`, `web-react/src/**/*.test.ts`, `.github/workflows/ci.yml`
Depends on: WEB-002, WEB-003, WEB-004, WEB-005

Problem:
Neither client has a test suite.
CI only runs Svelte type checking and a build.

Implementation:
1. Add Vitest for stores, sockets, formatting, and reducers.
2. Add Playwright for browser-level flows.
3. Test 32-game mapping and reconnect behavior.
4. Test API failure and demo fallback behavior.
5. Test arena stale state and ticker behavior.
6. Test keyboard-only play and accessibility snapshots.
7. Run tests against the production build artifact.
8. Keep React tests only until retirement.

Tests to add:
- Unit tests for every fixed client-state bug.
- Browser tests for mobile and desktop layouts.
- Contract fixtures shared with Python.
- A CI job that fails on console errors.

Acceptance:
- Client regressions are caught before deployment.

Rollback:
- Run the highest-value contract tests first and expand coverage incrementally.

## Phase 4 — Supply chain, operations, and documentation

### OPS-001 — Watchdog safety and truthful progress

Priority: P0
Owner: platform
Files: `scripts/watchdog.ps1`, `training/pipeline.py`, `training/journal.py`,
`tests/test_health_metrics.py`, `docs/TODO.md`
Depends on: SRV-007, TRN-007

Problem:
The watchdog has no mutex, resets crash-loop state on traceback changes, and
uses log silence/CPU activity as a proxy for progress. It can restart healthy
GPU-bound gates and loop forever on real failures.

Implementation:
1. Add a named Windows mutex and PID file.
2. Add a trainer heartbeat containing stage, iteration, step, and game progress.
3. Treat heartbeat/state advancement as progress, not CPU time.
4. Require consecutive stale observations before restart.
5. Persist crash-loop counters independently of log mtime.
6. Stop restarting after the configured failure budget.
7. Write a consumable `ALERT_TRAINER` file.
8. Run all health checks even when one fails.
9. Distinguish web, trainer, fleet, and feeder failures.
10. Exit non-zero when operator intervention is required.

Tests to add:
- A second watchdog instance exits without taking action.
- A GPU-bound gate with advancing heartbeats is not killed.
- A genuinely stuck trainer is restarted after the dwell period.
- Repeated failures stop the loop and raise an alert.
- A recovered iteration clears the failure counter.

Acceptance:
- Watchdog actions are based on explicit progress and bounded retries.

Rollback:
- Disable automatic restarts and alert only.

### OPS-002 — Fleet lifecycle and alert consumption

Priority: P1
Owner: platform
Files: `scripts/run_rust_workers.py`, `scripts/watchdog.ps1`,
`training/rust_workers.py`, `tests/test_rust_workers.py`
Depends on: OPS-001, TRN-005

Problem:
A transient one-worker dip can restart the whole fleet.
`ALERT_FLEET` is written but not consumed.
Orphaned temp files accumulate.

Implementation:
1. Require consecutive degraded observations before fleet restart.
2. Read and clear `ALERT_FLEET`.
3. Distinguish expected worker backoff from capacity loss.
4. Stop the supervisor before restarting workers.
5. Allow bounded graceful worker shutdown.
6. Sweep stale spool and ONNX temp files.
7. Expose active, restarting, and exhausted worker counts.
8. Preserve the last known-good model pointer during fleet recovery.

Tests to add:
- One transient worker restart does not restart the fleet.
- Sustained degradation triggers one bounded restart.
- `ALERT_FLEET` is consumed and cleared.
- Temp files older than the threshold are removed.
- Exhausted workers produce a non-zero supervisor exit.

Acceptance:
- Fleet recovery is deliberate, bounded, and observable.

Rollback:
- Disable automatic fleet restart and preserve manual controls.

### OPS-003 — Authoritative dependencies and environment

Priority: P0
Owner: platform
Files: `pyproject.toml`, `uv.lock`, `requirements.txt`, `.env.example`,
`README.md`, `scripts/launch_web.cmd`, `scripts/launch_trainer.cmd`,
`scripts/launch_fleet.cmd`, `scripts/launch_feeder.cmd`
Depends on: WEB-001

Problem:
The README directs users to an obsolete Flask/pip stack.
`onnxruntime` is used but undeclared.
`.env.example` does not match actual consumers and `.env` is not loaded.
Launchers assume ignored directories exist.

Implementation:
1. Make `pyproject.toml` and `uv.lock` authoritative.
2. Replace `requirements.txt` with a legacy pointer or remove it.
3. Declare `onnxruntime` in an appropriate dependency group.
4. Regenerate the lockfile in an authorized environment.
5. Rewrite the README quickstart for Python 3.13, `uv`, FastAPI, and Svelte.
6. Document `FSG_*`, `GAMBIT_*`, ORT, Stockfish, and model variables.
7. State explicitly whether `.env` is auto-loaded.
8. Parameterize launcher run, regime, and fleet settings.
9. Create `data/` and `runs/` before redirection.
10. Preflight interpreter, extension, ORT DLL, model, and web assets.
11. Emit actionable errors and non-zero exits.

Tests to add:
- A clean environment follows the README successfully.
- Missing ORT fails preflight with a clear message.
- Launchers create required directories.
- Every documented environment variable has a consumer.
- Legacy requirements cannot install the wrong server accidentally.

Acceptance:
- Installation and launch paths match the actual application.

Rollback:
- Keep the previous launcher scripts as `.legacy` references.

### OPS-004 — CI coverage and test efficacy

Priority: P1
Owner: platform/QA
Files: `.github/workflows/ci.yml`, `tests/**`, `pyproject.toml`,
`web/package.json`, `web-react/package.json`
Depends on: TRN-001, RUST-004, WEB-008

Problem:
CI misses ONNX/ORT paths and frontend tests.
Several tests pass on the bugs they are meant to guard.

Implementation:
1. Add job timeouts and artifact upload.
2. Add lockfile validation.
3. Use the locked Ruff version.
4. Add a separate ONNX-enabled extension job.
5. Add frontend unit/browser tests.
6. Add dependency and secret scanning.
7. Replace inversion-invariant class-order assertions.
8. Add directional gate and eval tests.
9. Add a behavioral eval-journal test.
10. Verify resume continuity by iteration and run ID.
11. Prevent new files from entering the lint quarantine.

Tests to add:
- A deliberately inverted class mapping fails.
- A scalar-broadcast accuracy bug fails.
- A skipped ORT artifact fails in required mode.
- A stale lockfile fails CI.
- A frontend contract regression fails CI.

Acceptance:
- Green CI exercises the production-critical paths.

Rollback:
- Keep new jobs optional briefly, then promote to required.

### OPS-005 — Documentation and legacy quarantine

Priority: P2
Owner: docs/platform
Files: `README.md`, `docs/ARCHITECTURE.md`, `docs/UPGRADE_PLAN.md`,
`docs/TODO.md`, `.opencode/agents/*.md`, `pyproject.toml`,
`training/server.py`, `training/persistence.py`, `training/critic_game.py`
Depends on: OPS-003

Problem:
Multiple documents describe incompatible current architectures.
Agent instructions reference wrong paths and deleted files.
Lint quarantine includes both dead code and a still-used module.

Implementation:
1. Rewrite README and architecture around FastAPI, `/ws`, Svelte, and Rust workers.
2. Mark dated audits and plans as historical.
3. Reconcile the upgrade-plan diagram and requirements.
4. Refresh agent paths, commands, and ownership.
5. Inventory consumers of each quarantined module.
6. Delete or isolate genuinely dead Flask/critic/persistence code.
7. Lint the still-used `stockfish_engine.py`.
8. Remove the nonexistent `train_server.py` exclusion.
9. Add a mapping from old documents to their replacements.
10. Update `docs/TODO.md` with every merged slice.

Tests to add:
- Documentation links resolve.
- Documented entry points exist.
- Quarantined files have an explicit owner and removal condition.
- Agent instructions reference existing paths.

Acceptance:
- A new contributor can identify the current architecture and entry points.

Rollback:
- Keep legacy code in an archived branch rather than the active tree.

### OPS-006 — Backup, restore, and retention verification

Priority: P1
Owner: platform
Files: `scripts/backup_run.ps1`, `scripts/restore_champion.py`,
`training/rust_workers.py`, `training/journal.py`, `tests/test_rust_workers.py`
Depends on: TRN-008, SRV-009

Problem:
Backup can report success with zero files when the destination is absent.
Restore is not routinely exercised.
Several artifact classes have independent unbounded retention.

Implementation:
1. Fail backup on missing destination, copy failure, or parse failure.
2. Verify checkpoint and state hashes after copy.
3. Exercise restore into a temporary directory.
4. Rotate watchdog, backup, launcher, and training logs.
5. Bound journal, spool, processed, ONNX, state, and temp retention independently.
6. Record bytes and file counts per artifact class.
7. Add a retention dry-run mode.
8. Document recovery point and recovery time objectives.

Tests to add:
- Missing destination fails the backup.
- A corrupted copy fails hash verification.
- Restore reproduces the champion pointer and state metadata.
- Dry-run reports exactly what would be deleted.

Acceptance:
- Backup success means a restorable artifact exists.

Rollback:
- Stop pruning and preserve all artifacts until verification is fixed.

### DEP-001 — Lockfile and runtime dependency integrity

Priority: P0
Owner: platform
Files: `pyproject.toml`, `uv.lock`, `.github/workflows/ci.yml`,
`scripts/export_onnx.py`, `scripts/bench_selfplay_backends.py`
Depends on: OPS-003

Problem:
ONNX Runtime is imported but not declared or locked.
A clean environment can export ONNX and then fail during parity verification.

Implementation:
1. Add a versioned `onnxruntime` dependency or optional export group.
2. Regenerate `uv.lock` in an authorized environment.
3. Add an import smoke check for export and benchmark tooling.
4. Pin the CUDA/CPU package variant appropriate to each platform.
5. Document the optional dependency in the README.
6. Keep `onnx` and `onnxruntime` versions compatible.
7. Add a CI job that installs the export group.

Tests to add:
- `import onnxruntime` succeeds in the export environment.
- Export and parity verification run in the designated job.
- A lockfile mismatch fails CI.

Acceptance:
- Every tracked import has a declared dependency.

Rollback:
- Disable the export job and mark the feature unavailable.

### DEP-002 — License and binary artifact provenance

Priority: P2
Owner: docs/platform
Files: `LICENSE`, `README.md`, `Cargo.toml`, `models/gambitnet-v2.onnx`,
`tests/fixtures/onnx_parity_v2.npz`, `scripts/export_onnx.py`,
`.gitattributes`
Depends on: DEP-001

Problem:
README and Cargo metadata claim MIT but no license file is tracked.
Generated ONNX and parity fixtures have no documented regeneration or checksum policy.

Implementation:
1. Add the intended license text.
2. Document model and fixture provenance.
3. Add regeneration commands and source checkpoint hashes.
4. Add checksum verification for binary fixtures.
5. Decide whether Git LFS is required.
6. Ensure tests fail clearly when artifacts are stale.
7. Keep generated artifacts out of unrelated diffs.

Tests to add:
- License metadata matches the license file.
- Fixture checksum matches the manifest.
- Regeneration produces the documented schema.

Acceptance:
- Binary artifacts are attributable and reproducible.

Rollback:
- Mark artifacts as externally supplied and skip dependent tests explicitly.

## Phase 5 — Regression-test hardening

### TEST-001 — Directional value and metric tests

Priority: P0
Owner: QA/training
Files: `tests/test_eval_set_class_order.py`, `tests/test_eval_set.py`,
`tests/test_training_model.py`, `tests/test_health_metrics.py`
Depends on: TRN-001, TRN-002

Problem:
Existing class-order and metric tests can pass under inverted or scalar-broadcast bugs.

Implementation:
1. Replace mean-only assertions with directional fixtures.
2. Add win-only, loss-only, draw-only, and mixed batches.
3. Assert exact target distributions.
4. Assert per-row accuracy on a mixed batch.
5. Assert masked policy denominators.
6. Add a behavioral eval-journal test.
7. Add a mutation-test checklist for each regression.

Tests to add:
- The old scalar-broadcast implementation fails.
- The old inverted class mapping fails.
- The old unmasked policy denominator fails.

Acceptance:
- Each named bug has a test that fails on the old code.

Rollback:
- Keep the tests even if implementation rollback is required.

### TEST-002 — Resume and crash-boundary tests

Priority: P0
Owner: QA/training
Files: `tests/test_training_resume.py`, `tests/test_rust_workers.py`,
`tests/test_training_pipeline.py`
Depends on: TRN-005, TRN-006, TRN-007

Problem:
Resume tests check counters but not masks, EMA pairing, or claim recovery.

Implementation:
1. Add mask-preservation assertions.
2. Add EMA/model step pairing assertions.
3. Inject crashes at claim, ingest, state-save, and acknowledge boundaries.
4. Assert claim reconciliation is idempotent.
5. Assert transient load errors do not delete valid state.
6. Assert iteration and run ID continuity.
7. Add checkpoint/pointer torn-write simulations.

Tests to add:
- Every crash boundary has a recovery assertion.
- A duplicate claim cannot duplicate replay examples.
- A stale EMA sidecar is not silently used.

Acceptance:
- Resume fidelity covers optimization dynamics, not just weights.

Rollback:
- Keep crash-injection tests disabled only behind an explicit slow-test marker.

### TEST-003 — Backend concurrency and protocol tests

Priority: P0
Owner: QA/backend
Files: `tests/test_api_play.py`, `tests/test_ws.py`, `tests/test_ws_hub.py`,
`tests/test_api_hardening.py`, `tests/test_engine.py`
Depends on: SRV-001 through SRV-010

Problem:
There is no coverage for claimable draws, eviction, admission under concurrency,
subscribe ordering, malformed JSON, or concurrent persistence.

Implementation:
1. Add claimable-draw move/restart tests.
2. Add eviction and lobby-bound tests.
3. Add engine/analysis admission tests.
4. Add subscribe snapshot-order tests.
5. Add malformed JSON and failed-subscription tests.
6. Add concurrent same-game persistence tests.
7. Add capability-token tests.
8. Replace wall-clock sleeps with events/condition variables where possible.

Tests to add:
- Every fixed backend bug has a deterministic regression.
- Concurrency tests use bounded waits and useful failure messages.

Acceptance:
- Backend protocol and persistence regressions are caught before deployment.

Rollback:
- Keep the tests and mark only genuinely flaky cases for rework.

### TEST-004 — Rust and ORT contract tests

Priority: P0
Owner: QA/Rust
Files: `gambit_core/src/**`, `tests/test_gambit_core.py`,
`tests/test_gambit_core_selfplay.py`, `tests/test_rust_workers.py`,
`.github/workflows/ci.yml`
Depends on: RUST-001 through RUST-004

Problem:
Rust tests skip the most important self-play path and contain stale schema/value assumptions.

Implementation:
1. Add real batch-size tree-shape tests.
2. Add FFI invalid-input tests.
3. Add rule-boundary differential tests.
4. Update ORT schema and value expectations.
5. Add required ORT discovery.
6. Add fixture checksum verification.
7. Add a CI job that cannot silently skip.

Tests to add:
- Duplicate expansion fails.
- Panic-inducing config fails as `ValueError`.
- Clock 100 versus 150 is distinguished.
- ORT self-play runs in the designated job.

Acceptance:
- Rust search/self-play contracts are exercised continuously.

Rollback:
- Keep the tests and gate only the expensive CUDA-specific cases.

## Phase 6 — Measurement-gated optimization

### PERF-001 — Benchmark protocol and baseline capture

Priority: P1
Owner: performance
Files: `scripts/bench_train.py`, `scripts/bench_selfplay_backends.py`,
`scripts/bench_batch_search.py`, `docs/OPTIMIZATION_PLAN.md`
Depends on: TRN-001 through TRN-008, RUST-004

Problem:
Historical benchmark numbers are noisy, use different configurations, and are
sometimes confounded by desktop GPU load.

Implementation:
1. Define a headless, idle-GPU benchmark protocol.
2. Record model hash, batch shape, precision, clocks, and driver versions.
3. Run at least three repetitions and report median and spread.
4. Separate collection, training, gating, and end-to-end throughput.
5. Record games/hour and strength per wall-clock hour where applicable.
6. Store raw results in a versioned artifact.
7. Reject comparisons with mismatched configurations.
8. Keep a baseline manifest for each optimization.

Tests to add:
- Benchmark output includes all required configuration fields.
- Mismatched baselines are rejected.
- Summary statistics are deterministic for a fixture.

Acceptance:
- Every optimization claim has a reproducible baseline.

Rollback:
- Discard results captured under contention.

### PERF-002 — Indexable replay sampling

Priority: P1
Owner: training/performance
Files: `training/trainer.py`, `tests/test_training_buffer.py`,
`scripts/bench_train.py`
Depends on: TRN-006, PERF-001

Problem:
`TrainingBuffer.sample` indexes a `deque`, making each random access O(n).
Large batches over a 40k buffer can spend substantial CPU time before GPU work.

Implementation:
1. Replace the deque with an indexable ring buffer.
2. Preserve max-size eviction semantics.
3. Preserve thread-safe add/sample behavior.
4. Keep the existing batch tuple contract.
5. Avoid per-sample Python object copies where possible.
6. Add a compatibility adapter for resume code expecting `.buffer`.
7. Benchmark samples/sec and memory before adoption.

Tests to add:
- Ring eviction matches deque eviction.
- Sampling without replacement is correct.
- Concurrent add/sample remains safe.
- Resume sees the same logical order.

Acceptance:
- Sampling cost is independent of buffer position.

Rollback:
- Retain the deque behind a configuration switch.

### PERF-003 — Enable and validate the M3 fast path

Priority: P1
Owner: training/platform
Files: `training/fastpath.py`, `scripts/launch_trainer.cmd`,
`scripts/train.py`, `tests/test_gambit_m3_fastpath.py`
Depends on: RUST-003, PERF-001

Problem:
The real trainer launcher does not enable `GAMBIT_CORE_FASTPATH`, so Python
gate/self-play paths use slower board and claim-draw implementations.

Implementation:
1. Add a profile field for the fast path.
2. Enable it for validated profiles.
3. Keep an environment override for emergency disable.
4. Verify FastBoard and python-chess agree on claims and FENs.
5. Measure gate and self-play throughput separately.
6. Record the setting in run metadata.

Tests to add:
- Fast-path and plain boards agree on terminal/claim cases.
- Profile configuration reaches the search.
- Disabling the override restores the plain path.

Acceptance:
- The production profile uses the validated fast path.

Rollback:
- Set `GAMBIT_CORE_FASTPATH=0`.

### PERF-004 — Remove duplicate spool decoding and globbing

Priority: P1
Owner: training/performance
Files: `training/rust_workers.py`, `tests/test_rust_workers.py`,
`scripts/bench_selfplay_backends.py`
Depends on: TRN-005, PERF-001

Problem:
Validation decodes every tensor and `read_game_record` decodes it again.
`collect_from_spool` re-globs and re-sorts the inbox on each claim iteration.

Implementation:
1. Decode each record once into a validated in-memory representation.
2. Reuse that representation for ingestion.
3. Cache the sorted candidate list within one collection call.
4. Refresh only when the directory changes.
5. Avoid decoding stale records that will be skipped.
6. Add byte and record counters.
7. Benchmark large-backlog behavior.

Tests to add:
- Validation and ingestion use the same decoded payload.
- Stale records are skipped without tensor decoding.
- Candidate ordering remains newest-first.
- Claim semantics are unchanged.

Acceptance:
- Each claimed record is decoded once per collection.

Rollback:
- Restore the previous read path behind a debug flag.

### PERF-005 — Batched arena evaluation

Priority: P2
Owner: training/performance
Files: `training/pipeline.py`, `training/ladder.py`,
`training/selfplay.py`, `scripts/bench_train.py`
Depends on: PERF-001, MEAS-001

Problem:
Parallel arena games share a synchronous evaluator, so threads issue independent
forward passes instead of one batched forward.

Implementation:
1. Use a queued/batched evaluator for arena games.
2. Preserve deterministic game-to-evaluator assignment.
3. Keep color and opening pairing intact.
4. Measure GPU utilization and games/hour.
5. Ensure batching does not change search results beyond tolerance.
6. Add backpressure when the evaluator queue is full.

Tests to add:
- Batched and unbatched evaluators return equivalent values.
- Arena pairing is unchanged.
- Queue shutdown does not drop games.

Acceptance:
- Arena throughput improves without changing match semantics.

Rollback:
- Use the synchronous evaluator.

### PERF-006 — Bounded state-save memory and verification

Priority: P1
Owner: training/performance
Files: `training/resume.py`, `tests/test_training_resume.py`
Depends on: TRN-006, PERF-001

Problem:
State saving builds full arrays plus a BytesIO copy.
Verification performs a full `torch.load`, and any exception can unlink the new state.

Implementation:
1. Stream NPZ data where practical.
2. Avoid duplicate full-buffer copies.
3. Verify zip/container structure without materializing every tensor.
4. Use a bounded subprocess for full verification if required.
5. Never unlink on `MemoryError` or transient `OSError`.
6. Keep the previous valid state until verification succeeds.
7. Record save and verification latency.

Tests to add:
- Simulated memory pressure preserves the previous state.
- A structurally valid state passes verification.
- A truncated state fails without deleting older states.
- Buffer contents remain correct after streaming.

Acceptance:
- State-save peak memory is bounded and failures are non-destructive.

Rollback:
- Keep the previous atomic save path and disable aggressive pruning.

## Phase 7 — Release, migration, and closure

### REL-001 — Migration rehearsal

Priority: P0
Owner: integration
Files: `docs/plans/**`, `scripts/**`, `tests/**`
Depends on: all P0/P1 implementation tasks

Implementation:
1. Inventory old and new database schemas.
2. Inventory old and new state-file formats.
3. Inventory old and new WebSocket contracts.
4. Rehearse migration on copies of representative artifacts.
5. Verify rollback at each migration step.
6. Record expected downtime and operator actions.
7. Confirm no service is started on the development PC during this pass.

Tests to add:
- Legacy DB migration preserves games and moves.
- Legacy state restores with compatibility warnings.
- Old journal lines remain readable.
- Rollback restores the previous artifact set.

Acceptance:
- Migration and rollback are documented and repeatable.

Rollback:
- Stop at the last verified migration checkpoint.

### REL-002 — Static review gate

Priority: P0
Owner: integration
Files: all changed files
Depends on: each implementation slice

Implementation:
1. Review every diff hunk against its task ID.
2. Check imports and references with static search.
3. Check for conflict markers and whitespace errors.
4. Verify public contracts are additive or versioned.
5. Verify new caches and queues have bounds.
6. Verify new background tasks have cleanup.
7. Verify no runtime verification is claimed.
8. Record review notes in the PR.

Tests to add:
- Not applicable; this is a review gate.

Acceptance:
- Every merged slice has an explicit static-review note.

Rollback:
- Revert the slice if its contract or ownership is unclear.

### REL-003 — Runtime verification gate

Priority: P0
Owner: integration/QA
Files: `.github/workflows/ci.yml`, `tests/**`, `docs/TODO.md`
Depends on: REL-001, REL-002

Implementation:
1. Schedule an authorized runtime window.
2. Run Python tests and lint.
3. Run Rust tests, Clippy, and formatting checks.
4. Run ONNX-enabled self-play tests.
5. Run frontend checks, builds, and browser tests.
6. Run clean-environment installation.
7. Run crash-injection and resume tests.
8. Run controlled benchmarks.
9. Record results and update the living TODO.

Tests to add:
- All tests written during the static-only phase.

Acceptance:
- No task is marked runtime-verified until this gate passes.

Rollback:
- Keep the system stopped and revert failing slices.

### REL-004 — Final backlog triage

Priority: P1
Owner: integration
Files: `docs/TODO.md`, `docs/plans/**`, `docs/reviews/**`
Depends on: REL-003

Implementation:
1. Mark each audit finding closed, deferred, or superseded.
2. Link the closing PR for every closed finding.
3. Record runtime evidence for every verified fix.
4. Move historical plans into a clearly labeled archive section.
5. Keep only measured optimizations and polish in the active backlog.
6. Reconcile duplicate findings across persona reports.
7. Publish a final summary with remaining risks.

Tests to add:
- Documentation links resolve.
- Every closed finding has evidence.

Acceptance:
- The active backlog is current, deduplicated, and actionable.

Rollback:
- Restore the previous TODO snapshot from git.

## Final definition of done

- All P0/P1 findings are closed or explicitly deferred with owner approval.
- Training targets and evaluation metrics share one documented definition.
- Resume preserves masks, EMA, RNG, claims, and counters.
- Checkpoints, pointers, and state have atomic recovery semantics.
- Public mutations require capabilities and bounded admission.
- Persistence and WebSocket ordering are deterministic.
- Rust FFI rejects invalid input without panics.
- One canonical frontend is built and served reproducibly.
- Clean installation and CI cover production-critical paths.
- Runtime verification has been executed in an authorized window.
- Performance changes have measured before/after evidence.
- The living TODO reflects the final state.

## Static-review disclaimer

This plan was written during a no-execution implementation pass.
No statement in this document asserts that a test, build, benchmark, server,
or training run was performed.
All runtime gates remain pending until explicitly authorized and recorded.
