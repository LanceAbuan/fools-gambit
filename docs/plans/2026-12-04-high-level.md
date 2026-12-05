# Fool's Gambit — High-Level Execution Plan

Date: 2026-12-04
Status: active
Scope: repository-wide correctness, durability, security, delivery, and optimization
Companion: [Technical implementation plan](2026-12-04-technical.md)
Source baseline: `9279386` plus the 2026-12-04 read-only audit
Owner directive: write and statically review code; do not run project code,
tests, builds, servers, or training on the development PC

## 1. Purpose

This plan turns the audit into an ordered, reviewable delivery program.
It is deliberately biased toward correctness before speed.
The central question is not whether the repository can produce more games.
The central question is whether its measurements and artifacts can be trusted.

The plan has four outcomes:

1. Make training targets and evaluation metrics semantically correct.
2. Make checkpoints, replay state, and spool ingestion crash-safe.
3. Make the public service bounded, authorized, and operationally honest.
4. Make one frontend and one deployment path reproducible.

Only after those outcomes are met should performance work be promoted.

## 2. Executive summary

The chess rules, Rust move generation, and differential-test foundation are strong.
The main risks sit at system boundaries.

The highest-risk boundary is between continuous engine values and WDL classes.
The second is between claimed spool files and durable replay state.
The third is between anonymous HTTP/WebSocket clients and finite host resources.
The fourth is between source code and the frontend artifact actually served.

The program therefore starts with training truth.
It then addresses durability and measurement.
It then hardens the network and persistence layers.
It then makes delivery reproducible.
It finishes with measurement-gated optimization.

## 3. Current-state baseline

### 3.1 Verified healthy surfaces

- Python tests passed before the no-execution directive: 662 passed, 8 skipped.
- Ruff lint passed.
- Rust tests passed: 36 tests.
- Rust Clippy passed with warnings denied.
- Svelte checking and production build passed under Node 22.
- React production build passed under Node 22.
- Python and npm dependency scans found no known vulnerabilities.
- SQLite uses parameterized queries, WAL, busy timeout, and transactions.
- Rust/Python perft, encoder, and movegen differential coverage is substantial.
- Run-state writes already use an atomic temp-file-and-rename pattern.

### 3.2 Verified risk surfaces

- Continuous values collapse into the WDL draw class.
- `value_acc` is computed against a scalar rather than per-row targets.
- Seeded parallel self-play consumes global NumPy RNG for Dirichlet noise.
- Resume drops PCR policy masks.
- Checkpoint, champion, and EMA artifacts are not one atomic unit.
- Spool files are claimed before their examples are durable.
- Gate size, Elo updates, and manual promotion provenance are weak.
- Anonymous callers can create engines and consume GPU/thread resources.
- Game IDs are the only mutation credential.
- Persistence rewrites full move history and snapshots outside the session lock.
- Claimable draws can raise after mutating the in-memory board.
- Session eviction and lobby filtering are ineffective.
- WebSocket subscribe ordering and sequence semantics are inconsistent.
- Two frontend lineages coexist and `web/dist` is not reproducible.
- `onnxruntime` is used but not declared.
- The documented pip installation path targets the obsolete Flask stack.
- Processed spool data has grown beyond 100 GB without a byte ceiling.
- Important Rust ORT tests skip by default and fail when enabled.

## 4. Goals

### 4.1 Correctness goals

- Preserve a meaningful value signal for continuous evaluations.
- Make every reported metric match its documented definition.
- Make Python and Rust agree on terminal and capped-game semantics.
- Make resume reproduce optimization dynamics, not just weights.
- Make every WebSocket frame ordered and run-scoped.

### 4.2 Durability goals

- Never acknowledge a spool game before it is recoverable.
- Publish checkpoints and pointers as one coherent generation.
- Keep the last known-good state usable after any single write failure.
- Bound disk usage with explicit count and byte policies.

### 4.3 Security and operations goals

- Require a capability for game mutation.
- Bound processes, threads, sockets, sessions, and GPU work.
- Separate liveness from readiness.
- Make health and watchdog signals actionable.
- Default network listeners to the least exposed interface.

### 4.4 Delivery goals

- Select one canonical frontend.
- Build the served artifact in the deployment path.
- Make clean-checkout installation deterministic.
- Ensure CI exercises the same code paths used in production.

## 5. Non-goals

- No attempt to prove chess strength during this implementation pass.
- No GPU benchmark campaign on the development PC.
- No live browser review while the owner wants services stopped.
- No wholesale rewrite of the training architecture.
- No replacement of the Rust chess crate solely for advisory hygiene.
- No deletion of historical audit documents.
- No unreviewed bulk formatting of the repository.
- No automatic deletion of the existing large spool without an explicit policy.

## 6. Guiding principles

1. Correctness precedes throughput.
2. A metric without provenance is not a metric.
3. A write is not durable until it is reload-verified.
4. A claim is not complete until recovery is defined.
5. Every queue and cache needs a hard bound.
6. Every public mutation needs a capability.
7. Every generated artifact needs one authoritative producer.
8. Every compatibility shim needs an owner and an exit condition.
9. Tests must fail when the bug they describe is reintroduced.
10. Static review is the current gate; runtime gates remain documented.

## 7. Workstreams

### WS-1: Training-signal correctness

Owner: training
Primary files: `training/trainer.py`, `training/pipeline.py`, `training/eval_set.py`

Deliverables:

- Soft WDL distributions for continuous values.
- Exact one-hot distributions for terminal game results.
- Correct per-row `value_acc`.
- Policy metrics restricted to rows with real policy targets.
- Shared target semantics between training and evaluation.
- Regression tests with directional and mixed-class assertions.

Exit gate:

- Continuous values produce non-degenerate WDL targets.
- Exact results retain their established class order.
- Masked policy rows do not dilute policy metrics.
- A reintroduced scalar-target bug fails a behavioral test.

### WS-2: Resume and artifact durability

Owner: training
Primary files: `training/resume.py`, `training/pipeline.py`, `training/rust_workers.py`

Deliverables:

- Persist and restore `policy_mask`.
- Pair EMA state with the atomic run-state payload.
- Atomically publish checkpoints and champion pointers.
- Add a recoverable spool claim protocol.
- Quarantine malformed records without losing valid neighbors.
- Reconcile claims after restart.
- Add byte-based processed-spool retention.

Exit gate:

- A crash at each claim/save boundary is recoverable.
- Resume preserves masks, EMA, RNG, and counters.
- A torn champion write cannot replace the last valid pointer.
- Retention enforces both count and byte ceilings.

### WS-3: Measurement integrity

Owner: training/measurement
Primary files: `training/ladder.py`, `training/ledger.py`, `training/eval_set.py`

Deliverables:

- Match-size-aware Elo updates.
- Minimum sample and decisive-game promotion floors.
- Honest manual-promotion provenance.
- One metrics writer with explicit source and freshness.
- Frozen eval-set identity and policy-mask metadata.
- Correct arena opening attribution under parallelism.

Exit gate:

- A 64-game result cannot have the same Elo delta as a 1-game result.
- Manual promotion cannot invent rating deviation.
- Metrics expose source, checkpoint, and timestamp.
- Parallel arena rows retain the correct opening for each game.

### WS-4: Backend security and resource governance

Owner: backend
Primary files: `server/api/play.py`, `server/engine.py`, `server/stockfish.py`,
`server/api/analyze.py`, `server/ratelimit.py`, `server/ws.py`

Deliverables:

- Per-game mutation capability tokens.
- Global engine/session/GPU admission limits.
- Dedicated bounded analysis executor.
- Hard rate-limit bucket cap.
- WebSocket connection, topic, frame, and origin limits.
- Loopback-first launcher behavior.
- Active-only lobby payloads and working session eviction.

Exit gate:

- Anonymous callers cannot mutate a game without its capability.
- Engine and analysis concurrency cannot grow without bound.
- The rate-limit map has a hard upper bound.
- Finished sessions do not accumulate in lobby fan-out.

### WS-5: Backend correctness and persistence

Owner: backend
Primary files: `server/engine.py`, `server/db.py`, `server/ws.py`,
`server/journal.py`, `server/main.py`, `server/model_server.py`

Deliverables:

- Claimable-draw handling without assertions.
- Immutable persistence snapshots taken under the session lock.
- Incremental move writes rather than full-history rewrites.
- Ordered subscribe-time snapshots.
- Run-scoped `game_end` events.
- Explicit metrics availability.
- Dependency-aware readiness.
- Lazy database initialization.
- Correct model cleanup and corrupt-PGN handling.

Exit gate:

- A claimable draw finishes or remains active by explicit policy, never 500s.
- A persisted game matches the in-memory game after concurrent requests.
- Snapshot frames precede live frames on every subscription.
- Importing the app does not create a database.
- Missing metrics cannot masquerade as a real zero-valued run.

### WS-6: Rust core and FFI correctness

Owner: Rust
Primary files: `gambit_core/src/mcts.rs`, `gambit_core/src/lib.rs`,
`gambit_core/src/position.rs`, `tests/test_gambit_core_selfplay.py`

Deliverables:

- No duplicate expansion within a wave.
- Validated `SearchConfig` values across FFI.
- Exact callback output shape checks.
- Correct automatic fifty-move semantics.
- Runnable ORT self-play tests with current schema expectations.
- Documented or normalized FEN strictness.

Exit gate:

- A wave evaluates each selected leaf at most once.
- Invalid alpha/epsilon/batch values raise `ValueError`, not `PanicException`.
- ORT tests run in the designated CI job.
- Capped-game value expectations match the current soft-target contract.

### WS-7: Frontend and deployment truth

Owner: client/platform
Primary files: `web/**`, `web-react/**`, `server/main.py`,
`.github/workflows/ci.yml`, launchers

Deliverables:

- One canonical client decision recorded and enforced.
- Reproducible frontend artifact in the serving path.
- Run-scoped live boards.
- Dynamic Watch capacity.
- Correct ticker lifecycle.
- Honest API-error fallback behavior.
- Accessible board semantics.
- Frontend regression tests for connection and state contracts.

Exit gate:

- A clean checkout can produce the exact served SPA.
- CI fails if the non-canonical client is the only buildable artifact.
- Trainer restarts cannot merge live games across runs.
- Network/API failures do not silently switch opponents.

### WS-8: Dependencies, CI, and documentation

Owner: platform/docs
Primary files: `pyproject.toml`, `uv.lock`, `requirements.txt`, `README.md`,
`.env.example`, `scripts/launch_*.cmd`, `.github/workflows/ci.yml`

Deliverables:

- One supported Python installation path.
- Declared ONNX Runtime dependency and refreshed lockfile.
- Accurate environment reference.
- Launcher preflight and directory creation.
- Lockfile, formatting, dependency, and secret-scanning gates.
- Current architecture and agent instructions.
- License and binary-artifact provenance.

Exit gate:

- A clean environment can install the documented stack.
- CI checks the lockfile and ONNX-enabled paths.
- README describes FastAPI/WebSocket, not the retired Flask app.
- Historical plans are clearly marked as historical.

## 8. Delivery phases

### Phase 0: Planning and branch hygiene

Entry criteria:

- Audit findings are consolidated.
- The owner has selected no-execution implementation mode.

Tasks:

- Publish the high-level plan.
- Publish the technical plan.
- Link both from `docs/TODO.md`.
- Commit documentation on a dedicated branch.
- Open a documentation PR.

Exit criteria:

- Both plans meet their requested line counts.
- The documentation PR is pushed.
- No service has been started.

### Phase 1: Training truth

Entry criteria:

- Planning PR is open.
- Training file ownership is assigned.

Tasks:

- Implement soft WDL targets.
- Fix `value_acc`.
- Preserve policy masks in eval and resume.
- Use per-game RNG for Dirichlet noise.
- Align capped-game semantics across backends.
- Make temperature a profile field.
- Correct SF encoder selection.
- Correct history ordering in export/warm-start probes.

Exit criteria:

- Static review finds one shared target definition.
- Tests are written for every corrected behavior.
- No runtime verification is claimed.

### Phase 2: Durability and measurement

Entry criteria:

- Phase 1 changes are committed or explicitly isolated.

Tasks:

- Add atomic checkpoint/champion/EMA publication.
- Add spool claim/reconcile protocol.
- Add byte-based retention.
- Fix Elo sample-size handling.
- Add promotion sample floors.
- Repair manual-promotion provenance.
- Add metrics source/freshness fields.

Exit criteria:

- Every write has a recovery story.
- Every rating has a source and sample count.
- Every retention policy has a hard bound.

### Phase 3: Service hardening

Entry criteria:

- Training changes are isolated from server changes.

Tasks:

- Add game mutation capabilities.
- Add global admission limits.
- Fix claimable draws and session eviction.
- Make persistence incremental and lock-consistent.
- Fix WebSocket ordering and run scoping.
- Add readiness and lazy DB initialization.
- Fix model cleanup and rate-limit eviction.

Exit criteria:

- Public mutations require capabilities.
- Concurrency limits are explicit and testable.
- No known request path mutates memory and then asserts.

### Phase 4: Rust and frontend contracts

Entry criteria:

- Backend contract changes are documented.

Tasks:

- Fix wave expansion and FFI validation.
- Enable ORT test discovery and update expectations.
- Align rule edge cases.
- Select the canonical frontend.
- Fix run-scoped live state and Watch capacity.
- Add frontend contract tests.
- Make deployment artifact generation reproducible.

Exit criteria:

- Rust tests exercise the intended paths.
- The served frontend is produced by one documented command.
- Client behavior matches server contracts.

### Phase 5: Dependency and documentation closure

Entry criteria:

- Functional changes have stabilized.

Tasks:

- Repair Python dependency declarations and lockfile.
- Update README and environment reference.
- Harden launchers and CI.
- Remove or isolate legacy code.
- Refresh agent instructions.
- Add license and artifact provenance.

Exit criteria:

- Clean installation is documented and reproducible.
- CI covers the production paths.
- Historical and current docs are distinguishable.

### Phase 6: Optimization

Entry criteria:

- Correctness and durability gates are satisfied.
- A runtime verification window is explicitly authorized.

Tasks:

- Benchmark ORT session reuse and graph options.
- Enable the existing fast path where validated.
- Replace deque sampling with an indexable ring.
- Remove duplicate spool decoding.
- Batch arena evaluation.
- Tune virtual loss and batch size.
- Measure end-to-end throughput and strength per wall-clock hour.

Exit criteria:

- Every optimization has a before/after measurement.
- No optimization changes target semantics without a new gate.

## 9. Milestone map

M0: Plans published and linked.
M1: Training targets and metrics are internally consistent.
M2: Resume and artifact recovery are coherent.
M3: Ratings and promotions have honest provenance.
M4: Public service has bounded admission and capabilities.
M5: Persistence and WebSocket contracts are deterministic.
M6: Rust and frontend contracts are aligned.
M7: Clean install and deployment are reproducible.
M8: Optimization is benchmark-gated.

## 10. Dependency order

- Soft targets precede evaluation metric changes.
- Evaluation metric changes precede promotion decisions.
- Resume mask persistence precedes PCR tuning.
- Atomic state precedes spool acknowledgement.
- Spool acknowledgement precedes aggressive retention.
- Game capabilities precede public exposure.
- Admission limits precede load testing.
- Persistence snapshots precede concurrency tests.
- Canonical frontend selection precedes deployment hardening.
- Dependency declaration precedes CI lockfile enforcement.
- ORT test enablement precedes ORT optimization.
- Runtime authorization precedes benchmarks.

## 11. Ownership model

- Training owns target semantics, replay state, and rating logic.
- Backend owns HTTP/WS contracts, persistence, and admission.
- Rust owns FFI validation, search-tree correctness, and ORT tests.
- Client owns rendering, accessibility, and client state.
- Platform owns dependencies, CI, launchers, and deployment.
- Docs owns the living index and historical labeling.
- Integration review owns cross-workstream contract changes.

## 12. Risk register

Risk: soft targets change optimization behavior.
Mitigation: preserve exact one-hot terminal targets and document the mapping.

Risk: stronger promotion floors stall all promotions.
Mitigation: make floors configurable and report insufficient-sample holds.

Risk: spool recovery duplicates games after a crash.
Mitigation: persist claim identities in the atomic state payload.

Risk: capability tokens break existing clients.
Mitigation: version the contract and update both clients together.

Risk: removing a frontend discards useful features.
Mitigation: inventory feature parity before archiving it.

Risk: lockfile regeneration changes many packages.
Mitigation: isolate dependency updates in a dedicated PR.

Risk: ORT tests expose more failures when unskipped.
Mitigation: update the contract tests first, then enable the CI job.

Risk: static-only implementation introduces syntax errors.
Mitigation: keep slices small, review diffs, and defer runtime gates explicitly.

Risk: retention deletes data needed for debugging.
Mitigation: enforce a documented byte ceiling with newest-first preservation.

Risk: documentation becomes stale again.
Mitigation: update `docs/TODO.md` with every merged slice.

## 13. Validation strategy

Current mode:

- Read the changed code.
- Review call sites and type shapes.
- Check imports and references with static search.
- Inspect diffs for whitespace and conflict markers.
- Write regression tests without executing them.
- Record that runtime verification remains pending.

Later authorized gates:

- Python unit and integration tests.
- Rust tests and Clippy.
- ONNX-enabled Rust self-play tests.
- Svelte/React checks and builds.
- Clean-environment install from the lockfile.
- Browser review at mobile and desktop sizes.
- Crash-injection and resume tests.
- Controlled GPU benchmarks.

## 14. Review checklist for every slice

- The change maps to a named plan task.
- The diff is limited to the owning workstream.
- Public contracts are additive or versioned.
- Error paths do not leave memory ahead of durable state.
- New caches and queues have explicit bounds.
- New background tasks have owners and cleanup.
- New metrics have definitions and provenance.
- New tests would fail on the old implementation.
- No runtime verification is claimed.
- `docs/TODO.md` is updated when the slice lands.

## 15. Commit and PR strategy

- Use one branch per workstream.
- Keep commits conventional and scoped.
- Push branches rather than `main`.
- Open a PR for each workstream.
- Keep documentation PRs separate from functional PRs.
- Include static-review notes in every PR.
- Call out any test that was written but not executed.
- Do not merge unrelated formatting churn.

## 16. Definition of done

A task is done when:

- Its implementation is present and statically reviewed.
- Its regression tests are written.
- Its contract changes are documented.
- Its failure and rollback behavior are understood.
- Its owning workstream accepts the diff.
- Its PR is pushed.

The program is done when:

- All P0/P1 audit findings are closed or explicitly deferred.
- Clean installation and deployment are reproducible.
- Runtime verification has been scheduled with clear gates.
- The remaining backlog contains only measured optimizations and polish.

## 17. Immediate next actions

1. Publish this plan and the technical companion.
2. Open the documentation PR.
3. Start WS-1 training-signal corrections.
4. Start WS-2 durability corrections in parallel where files are disjoint.
5. Start WS-4/WS-5 backend hardening after contract notes are shared.
6. Start WS-6 Rust corrections independently.
7. Start WS-7 frontend contract fixes after the canonical-client decision.
8. Keep every service stopped throughout this implementation pass.

## 18. Backlog index

HL-001: Publish high-level plan.
HL-002: Publish technical plan.
HL-003: Link plans from the living TODO.
HL-004: Open documentation PR.
HL-005: Implement soft WDL targets.
HL-006: Fix value accuracy calculation.
HL-007: Preserve policy masks through eval and resume.
HL-008: Make self-play RNG reproducible.
HL-009: Align capped-game semantics.
HL-010: Add profile temperature control.
HL-011: Correct SF encoder selection.
HL-012: Correct probe history ordering.
HL-013: Add atomic checkpoint publication.
HL-014: Add atomic champion publication.
HL-015: Pair EMA with run state.
HL-016: Add recoverable spool claims.
HL-017: Add byte-based spool retention.
HL-018: Make Elo match-size aware.
HL-019: Add promotion sample floors.
HL-020: Repair manual promotion provenance.
HL-021: Add metrics availability and source.
HL-022: Add game mutation capabilities.
HL-023: Bound engine and GPU admission.
HL-024: Bound analysis executor usage.
HL-025: Fix claimable draw handling.
HL-026: Fix session eviction and lobby filtering.
HL-027: Make persistence incremental and lock-consistent.
HL-028: Fix WebSocket subscribe ordering.
HL-029: Add run-scoped game-end events.
HL-030: Add readiness and lazy DB initialization.
HL-031: Fix model cleanup and rate-limit bounds.
HL-032: Fix Rust wave expansion.
HL-033: Validate Rust FFI configuration.
HL-034: Enable and repair ORT tests.
HL-035: Align Rust rule edge cases.
HL-036: Select canonical frontend.
HL-037: Fix run-scoped client state.
HL-038: Fix Watch capacity and ticker lifecycle.
HL-039: Add frontend contract tests.
HL-040: Make deployment reproducible.
HL-041: Repair Python dependency declarations.
HL-042: Update environment and launcher docs.
HL-043: Harden CI gates.
HL-044: Refresh architecture and agent docs.
HL-045: Add license and artifact provenance.
HL-046: Benchmark ORT and fast paths.
HL-047: Optimize replay sampling.
HL-048: Measure end-to-end throughput.

## 19. Notes

This plan intentionally records runtime verification as a separate gate.
The absence of a local test run is not evidence of correctness.
It is a constraint on how the implementation must be reviewed and documented.
Every PR must preserve that distinction.
