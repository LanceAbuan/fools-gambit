# Fool's Gambit — Training Engine Redesign

Date: 2026-12-06
Status: in-progress (see §14 execution ledger)
Scope: training engine, Rust hot path, artifact/measurement boundaries
Source baseline: `4e3994e` on `staging` (React frontend merged)
Companion: [High-level frontend plan](2026-12-06-frontend-rebuild-high-level.md)
Owner directive: redesign the training engine; no training runs
Hard constraints:

- Do not start training, self-play, arena, export, or GPU benchmark jobs.
- Do not interfere with the GPU workload currently training a market model.
- Preserve existing checkpoints, run lineage, replay data, and archives.
- Use static review and CPU-light tests only.
- Keep the current trainer operational until a replacement is proven.
- Land changes as small PRs into `staging`; `main` remains untouched.

## 1. Intent

The current system can train, but its architecture has grown by accretion. The
training loop, data providers, checkpoint publication, resume state, metrics,
and serving contracts are coupled through large modules and shared files. That
makes correctness hard to prove and performance hard to change safely.

This redesign separates the system into explicit planes:

1. **Rules and search core** — deterministic Rust primitives.
2. **Self-play execution** — worker processes with a stable game-record contract.
3. **Learning** — model, optimizer, replay, and target semantics.
4. **Measurement** — frozen evaluation, gates, ratings, and provenance.
5. **Artifacts** — immutable, versioned, atomically published outputs.
6. **Orchestration** — a small state machine that coordinates the planes.
7. **Serving** — a read-only consumer of published artifacts.

The goal is not a rewrite for its own sake. The goal is a system whose
correctness, throughput, and recovery behavior can be changed independently and
verified without a GPU.

## 2. Design principles

1. **No training during redesign.** The current GPU workload is off-limits.
2. **Strangler migration.** New components land beside the current pipeline;
   the existing trainer remains runnable until parity is demonstrated.
3. **Contracts before code.** Every boundary has a versioned schema and a
   contract test.
4. **Determinism is a feature.** Given a run spec and seed, the same inputs
   produce the same event stream and artifacts.
5. **Artifacts are immutable.** Publication is an atomic pointer swap, never an
   in-place mutation.
6. **Measurement is independent.** The gate/evaluator does not share mutable
   state with the learner.
7. **The server is a consumer.** It reads published artifacts; it does not
   reach into trainer internals.
8. **CPU-only verification.** Most tests use synthetic fixtures and in-memory
   implementations; GPU tests are explicitly gated.
9. **One source of truth per fact.** Configuration, metrics, and lineage are
   not duplicated across ad-hoc files.
10. **Rollback is a first-class operation.** Every migration step has a
    compatibility path back to the current pipeline.

## 3. Target architecture

### 3.1 Rules and search core (Rust)

`gambit_core` becomes a stable, versioned library with a narrow API:

- Position/movegen/encoder primitives.
- MCTS with explicit history and terminal semantics.
- Self-play game generation with a typed result.
- Batched evaluation through a caller-provided evaluator.
- No Python object ownership in hot paths.
- No direct knowledge of runs, checkpoints, metrics, or files.

The Python binding is a thin adapter. Rust types do not leak into orchestration.

### 3.2 Self-play execution

Workers are replaceable implementations of one contract:

```text
GameSource.next_batch(spec, model_ref, rng_stream) -> GameBatch
```

A `GameBatch` contains:

- Schema/version and producer identity.
- Model/artifact reference and weight version.
- Seed/opening provenance.
- Game result, termination, and move history.
- Training examples with policy masks and root values.
- Content hash for deduplication and integrity.

The initial implementation can wrap the existing Rust workers. The contract
allows a future in-process, distributed, or remote source without changing the
learner.

### 3.3 Learning

The learner owns:

- Model and optimizer construction.
- Replay buffer and sampling policy.
- Target construction (policy, value, masks).
- Optimization step and EMA.
- Learner-side RNG stream.
- Learner metrics.

It does not know how games were produced or how artifacts are served.

### 3.4 Measurement

Measurement is a separate service/module with:

- Frozen, content-addressed evaluation sets.
- Fixed anchor opponents and opening sets.
- Gate state machines (baseline, screen, confirm, promote).
- Rating updates with explicit uncertainty.
- Immutable gate records and reproducible decisions.
- A metrics event stream with provenance and schema version.

Promotion decisions must be replayable from recorded inputs.

### 3.5 Artifacts

Artifacts are content-addressed and described by manifests:

- Model weights and config.
- ONNX export and opset/encoder version.
- Replay/eval-set references.
- Run spec and code/config hashes.
- Parent artifact and lineage.
- Integrity hashes.

Publishing writes a new manifest and atomically updates a channel pointer
(`latest`, `champion`, `candidate`). Readers never observe partial artifacts.

### 3.6 Orchestration

A small state machine coordinates:

```text
collect -> train -> evaluate -> gate -> publish -> checkpoint
```

Each transition is an event. Resume replays the event log and artifact
manifests rather than reconstructing intent from scattered files.

### 3.7 Serving

The server reads published channels and manifests. It does not know trainer
paths, spool directories, or optimizer state. Model reloads are atomic and
versioned.

## 4. Migration strategy

### Phase A — contracts and fixtures (CPU-only)

- Define run spec, event, and artifact manifest schemas.
- Add deterministic RNG stream utilities.
- Add contract tests and synthetic fixtures.
- No production behavior changes.
- Defer gate-evidence and `GameBatch` schemas until their measurement and
  worker contracts are extracted; do not invent parallel formats in isolation.

> Amendment 2026-12-08: measurement, learner, and orchestrator *contracts*
> were merged during Phase A (PRs #265–#267) as inert, CPU-tested modules.
> The deferral above now applies to their **extraction wiring** (the actual
> Phase C/D/E migrations), not to the schema definitions themselves. See §14
> for the accepted-deviation record.

### Phase B — artifact registry (CPU-only)

- Implement content-addressed artifact storage and atomic channel pointers.
- Add a compatibility reader for existing `champion.json` and `latest.json`.
- Verify with temporary directories and synthetic files.

> Amendment 2026-12-08: the registry itself landed with Phase A (PR #264).
> The serving-side migration — manifest-first `model_server` resolution with
> legacy `champion.json` fallback and per-session pinning — landed as PR
> #268 (§9 steps 2–3). Still open in Phase B: trainer-side manifest
> publishing (§9 step 1), the `latest.json` (worker ONNX) compatibility
> reader, and `/api/checkpoints` backed by the registry.

### Phase C — learner extraction (CPU-only tests)

- Extract model/optimizer/replay/target logic behind learner interfaces.
- Keep the existing `run_training` path as the default.
- Add parity tests on tiny synthetic batches.

### Phase D — measurement extraction (CPU-only tests)

- Extract gate/rating/eval logic behind measurement interfaces.
- Replay historical gate records and compare decisions.
- Keep existing ledger/metrics output compatible.

### Phase E — orchestrator shadow mode (CPU-only)

- Run the new state machine against recorded game batches and synthetic
  artifacts.
- Compare event streams and outputs with the current pipeline on fixtures.
- No live training.

### Phase F — opt-in integration (future, explicitly gated)

- Add a new CLI entry point behind an explicit flag.
- Require owner approval before any real training run.
- Keep the old pipeline as the default until the new path is proven.

## 5. Workstreams

| Workstream | Scope | Verification |
|---|---|---|
| ENG-1 | Run spec, schemas, RNG streams | Unit/property tests |
| ENG-2 | Artifact registry and manifests | Temp-dir integration tests |
| ENG-3 | Event envelopes and append-only log | Contract/corruption tests |
| ENG-4 | Learner interfaces and extraction | Tiny CPU parity tests |
| ENG-5 | Measurement/gate extraction | Historical replay tests |
| ENG-6 | Orchestrator state machine | Synthetic event tests |
| ENG-7 | Rust core API stabilization | Rust tests + FFI contract tests |
| ENG-8 | Serving integration | Server contract tests |
| ENG-9 | Migration tooling and docs | Fixture-based migration tests |

## 6. Verification policy

- No training, self-play, arena, or GPU benchmarks in this phase.
- CPU tests must be fast, deterministic, and isolated.
- GPU-dependent tests are marked and skipped unless explicitly enabled.
- Historical data is read-only input for replay tests.
- Every new module has unit tests and a documented contract.
- Every migration step has a rollback path.

## 7. Open questions

1. Should the new engine live in `training/engine/` or a separate top-level
   package? Default: `training/engine/` to reuse existing packaging.
2. Should the event log be JSONL, SQLite, or both? Default: JSONL for
   append-only events plus SQLite for indexed queries if needed.
3. Should artifacts use a custom manifest or an existing format? Default:
   small JSON manifests with explicit schema versions.
4. How much of the existing Rust FFI should be preserved? Default: preserve
   behavior, narrow the surface, and version it.
5. What is the minimum proof required before any future training run? Default:
   contract tests, deterministic replay, artifact parity, and owner approval.

## 8. Initial evidence from the current tree

The redesign is motivated by concrete concentration of responsibility, not by
aesthetics.

| Module | Lines | Responsibilities currently mixed together |
|---|---:|---|
| `training/pipeline.py` | 1,883 | Run config, model/optimizer setup, resume, champion loading, heartbeat, collection, optimization, health metrics, frozen eval, EMA, ONNX export, journal, metrics, checkpoint ladder, arena gate, ledger, HF upload |
| `training/selfplay.py` | 1,781 | Legacy MCTS, fast board, evaluator batching, search config, game generation, streaming, terminal/censored semantics |
| `training/rust_workers.py` | 914 | Spool schema, tensor codec, validation, claims/recovery, retention, model pointer, ONNX export, worker watcher |
| `training/regimes.py` | 688 | Regime config, lineage paths, data providers, Stockfish lifecycle, RNG, warm starts |
| `training/resume.py` | 573 | Profile signature, replay serialization, checkpoint loading, warm-start resolution, state restore |
| `training/ladder.py` | 558 | Arena matches, promotion decisions, rating updates, SPRT/opening integration |
| `training/persistence.py` | 528 | Legacy metrics/event/opening/improvement persistence unrelated to the v2 run state |
| `training/trainer.py` | 500 | Replay buffer, target construction, legacy training helpers |
| `gambit_core/src/*.rs` | ~4,064 | Rules, encoder, MCTS, self-play, ORT, FFI, tests |

Specific architectural pressure points:

- `run_training` is a single function spanning collection, optimization,
  evaluation, gating, checkpointing, metrics, and resume.
- `TrainingProfile` and `RegimeConfig` both carry overlapping knobs; some
  regime fields are not authoritative for the pipeline.
- The spool format is JSONL with base64 tensors. It is inspectable but large,
  expensive to encode/decode, and tightly coupled to the worker implementation.
- Resume reconstructs intent from profile signatures, state files, champion
  pointers, ledger replay, and spool claims rather than from one event history.
- Checkpoint, EMA, optimizer, replay, and champion state are separate writes
  with compatibility shims, making atomicity and provenance difficult to prove.
- Metrics are assembled from trainer files, ledger replay, journal timestamps,
  and process probes; the UI must infer freshness and gate state.
- The Rust core already owns the hot path, but its Python-facing surface mixes
  low-level primitives with high-level self-play and model-loading concerns.
- Tests are numerous and valuable, but many are integration tests around the
  current module layout rather than contract tests around stable boundaries.

These observations justify the target architecture above. They do not imply
that the current code is incorrect; they imply that future changes are harder
to verify than they need to be.

## 9. Artifact and serving findings

The current artifact flow is functional but implicit:

- Training writes `runs/<regime>/<run-id>/checkpoints/<tag>.pt`, a
  regime-level `champion.json`, `data/metrics.json`, `data/train_log.jsonl`,
  and `data/arena.jsonl` as independent commits.
- The server selects a champion by scanning `runs/*/champion.json` and taking
  the greatest pointer mtime (`server/model_server.py:112-131`). That is a
  filesystem side effect, not an explicit promotion decision.
- A play session is not pinned to a model. `model_server.current()` is called
  per move (`server/model_server.py:176`), so a promotion can change the NN
  opponent mid-game.
- Checkpoints and pointers are individually atomic, but the generation is not.
  A crash can leave a checkpoint, pointer, ledger, metrics, and resume state
  disagreeing with one another.
- `champion.json` has no schema version or checkpoint hash. The server trusts
  the checkpoint's embedded config and ignores the pointer's duplicate config.
- The worker ONNX channel is stronger: `latest.json` carries a filename,
  SHA-256, and weight version (`training/rust_workers.py:761-803`).
- Server and trainer paths are configured independently (`FSG_*` versus CLI
  flags), so a non-default trainer can be invisible to the server.
- `/api/checkpoints` lists `data/checkpoints`, while the pipeline writes
  `runs/<regime>/<run>/checkpoints`; the standard layout makes that endpoint
  structurally empty.
- Watch telemetry is a global side channel. Run scoping is left to the client,
  and the Rust path relies on a replay feeder that synthesizes journal frames.

The target artifact/serving design is:

```text
artifacts/
  models/<model_id>/
    manifest.json        # schema, model_id, run/regime/tag, encoder/value-head
                         # contract, config, hashes, lineage
    model.pt             # immutable, verified
    exports/model.onnx   # optional derivative of the same model_id
  channels/
    champion.json        # schema_version, generation, model_id,
                         # manifest_sha256, promoted_at, reason
    candidate-<regime>.json
  runs/<run_id>/
    run.json
    status.json          # heartbeat, stage, gate_in_progress, generation
    events.jsonl         # versioned run-scoped telemetry
    state/...
    spool/...
```

Publication must write and verify the complete model bundle, atomically rename
it into place, and then atomically advance the channel through one serialized
publisher. Serving must resolve the channel to a hashed bundle, reject
unsupported contracts explicitly, cache by `model_id`, and keep the previous
verified bundle active on failure. Sessions must pin `model_id` for their
lifetime.

Migration is additive:

1. Write manifests/bundles while continuing to emit today's files.
2. Teach `model_server` to prefer manifests with legacy fallback. *(landed — #268)*
3. Pin sessions and switch `/api/checkpoints` to the registry. *(session pinning landed — #268; registry-backed `/api/checkpoints` and client contract landed — #311)*
4. Move trainer/worker telemetry to run-scoped event envelopes.
5. Retire mtime selection, absolute checkpoint paths, the replay feeder, and
   the unmounted legacy control surface. *(mtime selection is now only the legacy fallback order — #268; full retirement open)*

## 10. Measurement findings

The measurement chain needs the same separation as the artifact chain. The
current numerical primitives are useful, but evidence, estimates, decisions,
and projections are not one reproducible pipeline.

- The two-stage gate plays screen and confirmation games, but the ledger row
  records only the screen W/D/L and `games`; `promoted` may reflect the
  combined result. Confirmation can therefore bypass the configured promotion
  policy, and the decision cannot be replayed from the ledger
  (`training/pipeline.py:1531-1613`).
- The promotion branch changes champion tag/model/path without assigning the
  candidate's Glicko record to the live champion state
  (`training/pipeline.py:1615-1620`). Live state and ledger replay can then
  disagree about the champion's rating identity.
- Gate evidence is lossy. Ply-capped games become draws; termination is
  discarded; parallel results are yielded in completion order while openings
  are appended by game index. A journal row can therefore pair a result with
  the wrong opening (`training/selfplay.py:1767-1780`,
  `training/ladder.py:417-425`, `training/ladder.py:473-480`).
- Promotion remains a heuristic without a controlled false-positive rate.
  Threshold+RD is the operative path at normal gate sizes; default floors still
  permit tiny-sample promotion in some paths.
- Live lineage Elo, ledger-replay Elo, and manually promoted ratings are
  different estimators with the same label. Decisive self-match rows are not
  net-zero in `recompute_elos` (`training/ledger.py:124-141`).
- The frozen eval set has no manifest, source/seed, encoder/value semantics,
  class balance, or content hash. Scores are point estimates, can be computed
  on the live model while the gate uses EMA weights, and failures are swallowed
  (`training/eval_set.py:57-109`, `training/pipeline.py:1248-1294`).
- Metrics are per-key merges from potentially different evidence generations.
  The served document does not consistently carry artifact, evidence,
  estimator, sample, interval, or censoring provenance.
- Resume signatures omit measurement settings such as eval-set identity,
  SPRT parameters, RD cap, screen/confirm settings, arena sims/backend, and
  Elo anchor/K (`training/resume.py:85-118`).

**Post-review hardening (2026-12-16):** confirmation W/D/L and fresh-opening
stats are now recorded in ledger/journal rows (#314); promotion moves the live
champion Glicko identity with the tag, self-match Elo rows are net-zero, and
parallel arena results stay paired with planned openings (#318); frozen eval
sets now carry a sidecar manifest (hash, seed, shape, class balance) and
auto-bootstrap from the replay buffer when missing (#316); measurement/search
settings ride in the resume signature (#318); group opens the registry-backed
`/api/checkpoints` contract (#311). Remaining research items include per-game
termination/censoring evidence in match aggregates, controlled promotion
false-positive rates, and full metrics evidence envelopes.

The target measurement architecture is:

```text
MeasurementSpec + ArtifactRef
        |
        v
append-only GateEvidence (per game, all stages)
        |
        v
pure decide(evidence, spec) -> promote | hold | inconclusive
        |
        v
canonical estimators (paired strength/progress + uncertainty)
        |
        v
single-writer projection with provenance envelope
```

Required properties:

1. **Versioned measurement spec.** Anchor, fixed N/pairs, opening seed/book,
   sims, max plies, backend, draw/censoring policy, promotion rule, alpha, and
   sample floors are part of resume identity.
2. **Append-only raw evidence.** Each game records gate id, artifact hashes,
   opening FEN, pair id, colour, result, termination, and config. Aggregates
   are derived, never the sole record.
3. **One pure decision function.** It consumes all gate stages, enforces
   floors, and produces a replayable decision. Confirmation cannot bypass the
   configured policy.
4. **Canonical estimators.** Fixed-N frozen-anchor, colour-paired evaluation
   with paired confidence intervals is the strength/progress measure. Elo and
   Glicko are versioned derived views over the same evidence, not competing
   truths.
5. **Artifact-identical evaluation.** The model scored by frozen eval is the
   exact artifact being gated, including EMA selection.
6. **Single-writer projection.** Every served number carries value, estimator,
   artifact, evidence id, sample/decisive/censored counts, interval, anchor,
   and spec hash, or an explicit unavailable/null state.
7. **Explicit censoring.** Ply-capped or otherwise censored games are marked
   and excluded from strength evidence by policy.

The redesign should preserve the tested numerical primitives (Glicko-2,
SPRT arithmetic, candidate-perspective scoring, deterministic mirrored
openings, WDL class order, policy masks, and evaluator zero-leakage) while
replacing the evidence and projection boundaries around them.

## 11. Rust core findings

The Rust crate is a strong parity-tested rules/search kernel, but its current
API is not yet a stable training-engine boundary. The redesign should preserve
the tested primitives while making history, failure, and ownership explicit.

### Contracts to preserve

- Copy-on-make `Position`, explicit en-passant/clock state, python-chess move
  ordering, and claim-relevant transposition keys
  (`gambit_core/src/position.rs`).
- Centralized, versioned encoder and policy indexing
  (`gambit_core/src/encoder.rs`).
- Arena tree, negamax backup, virtual loss, forced playouts, and wave search
  (`gambit_core/src/tree.rs`, `gambit_core/src/mcts.rs`).
- Strict ORT output rank/shape and finiteness checks
  (`gambit_core/src/ort_eval.rs`).

### Risks to remove

1. **History has multiple implicit contracts.** `GameHistory`/`Seq`, ORT's
   prior-position window, and encoder repetition windows are related but not
   represented by one validated type. A caller can request different
   repetition semantics accidentally.
2. **The Python evaluator bridge is not history-aware.** It receives FENs and
   the default history evaluation discards replayed ancestry, so v2 callback
   searches can adjudicate repetition correctly while encoding the wrong
   history planes (`gambit_core/src/lib.rs:639-715`).
3. **FFI shape validation is too weak.** Flattening arbitrary arrays and
   checking only element counts can accept transposed policy/value outputs
   (`gambit_core/src/lib.rs:575-637`).
4. **Evaluator failures are not typed.** ORT failures panic; the Python bridge
   substitutes neutral rows and continues before re-raising
   (`gambit_core/src/mcts.rs:88-112`,
   `gambit_core/src/ort_eval.rs:326-358`).
5. **Self-play bypasses validated config constructors.** Raw parameters can
   create zero-simulation searches, non-finite temperatures, or invalid PCR
   probabilities (`gambit_core/src/lib.rs:314-364`).
6. **Terminal/censoring semantics are spread across layers.** Automatic draws,
   claimable draws, checkmate, ply caps, and capped-game value policy need
   explicit types rather than comments.
7. **Operational reporting is not authoritative.** `used_cuda` is not a
   verified post-commit provider assignment, and `weight_version` is echoed
   without proving model identity.

### Target Rust boundaries

- **`gambit_core`**: pure Rust, no mandatory PyO3, NumPy, or ORT dependency.
  Owns `GameState`/`History`, versioned encoding, validated search/self-play
  configs, `Evaluator::evaluate(...) -> Result`, reusable `SearchWorkspace`,
  persistent `SelfPlayRunner<E>`, and compact `GameRecord`/`ExampleBatch`.
- **`gambit_ort`**: persistent ORT session, verified model metadata, explicit
  requested/actual execution-provider reporting, reload only when the model
  identity changes.
- **`gambit_py`**: PyO3/NumPy conversion only. Existing FEN-string functions
  remain compatibility and differential-test APIs, not the hot interface.

The hot path should use one explicit `HistoryView` with cached repetition
metadata, strict shape validation, typed evaluator errors, reusable scratch
buffers, and contiguous example batches crossing FFI. Python remains the
research/parity oracle for rules and encoding; it should not independently
evolve a second production search path.

### Performance work deferred until after contracts

The highest-value opportunities are persistent ORT sessions, incremental
history/repetition metadata, single-batch wave evaluation, reusable search
scratch, flat child-edge storage, caller-owned output buffers, and one
contiguous `ExampleBatch` crossing FFI. These are intentionally sequenced
after the contract work: optimizing the current implicit interfaces would make
the redesign harder to verify and would require GPU/benchmark work that is
outside this phase.

## 12. Pipeline and recovery findings

The pipeline review confirms that the main redesign risk is not only module
size; it is the absence of one durable commit boundary.

### Required invariants

1. **Data durability precedes claim acknowledgement.** A spool claim may be
   committed only when the examples it references are durable. Today an OOM
   fallback can save state with an empty buffer while committing and
   acknowledging the claims, making those games unrecoverable
   (`training/resume.py:323-359`, `training/pipeline.py:1749-1776`).
2. **Resume must have an explicit exactness policy.** Persisting only the
   newest 30,000 of a 40,000-row buffer and fp16-quantizing policies changes
   the replay distribution and targets. That may be an acceptable policy, but
   it is not an exact rebuild and must be declared, versioned, and measured.
3. **RNG streams must be coordinate-derived or fully persisted.** Saving only
   the root NumPy bit-generator state misses `SeedSequence.spawn()` child
   counters. Derive per-game streams from
   `(run_seed, iteration, game_index, purpose)` so resume cannot reissue them.
4. **One commit record binds a generation.** Iteration, model/EMA state,
   optimizer, replay segments, claims, weight version, champion, and gate
   outcome must be committed as one logical generation. Independent writes can
   otherwise produce a promoted pointer with old state or workers generating
   from weights the resumed trainer no longer owns.
5. **Run identity is explicit.** Reusing a run id without an explicit resume
   must fail, and resuming a missing state directory must not silently start a
   new lineage. Behavior-changing fields belong in the resume signature.
6. **Starvation is an idle state, not a training step.** If the fresh-data
   floor is not met, the coordinator should record an idle/no-export iteration
   rather than optimize the old buffer and publish a new weight version.
7. **Cadence and regime phase are durable state.** Wall-clock ladder markers
   and hybrid distill/self-play phase must not restart from process uptime on
   every resume.
8. **Throughput has a defined denominator.** `games_per_hour` must state
   whether it measures fleet production, collection, or end-to-end iteration
   throughput; backlog drains cannot be reported as fleet production.

### Target coordinator

```text
COLLECT -> COMMIT_DATA -> OPTIMIZE -> PUBLISH -> EVALUATE -> COMMIT_STATE
```

Each transition is idempotent and keyed by `(run_id, iteration, attempt)`.
The coordinator writes a run-scoped commit manifest (SQLite WAL or one
atomically replaced manifest) that binds the exact generation. Content-addressed
artifacts are written and verified first; channel pointers move only after the
commit record is durable.

The data plane uses immutable game/example shards with deterministic IDs and
ordering. Spool claims become leases committed only after shard durability.
Workers receive explicit credits/backpressure so they pause or throttle when
the trainer lags instead of creating work that will later be discarded.

The evaluation plane runs as a separately budgeted job with frozen neutral
sets, per-game evidence, and a single derived rating projection. CPU
orchestration, encoding, spool, and replay are separated from GPU inference
and optimization; persistent bounded inference workers serve both self-play
and arena with per-model-version batching.

### Preserve

- Atomic checkpoint write plus reload verification.
- Atomic state container checks and readable-state fallback.
- Versioned spool schema, validation, atomic file publication, and the
  two-phase claim/ack/recover concept.
- Frozen champion snapshots, tag/path integrity checks, heartbeat, WDL soft
  targets, policy masks, and seeded gate-opening derivation.

### Replace

- The monolithic loop and multi-file implicit transactions.
- Global JSON/JSONL ownership shared across runs, regimes, and scripts.
- In-memory-only pending-claim ownership and best-effort buffer persistence.
- Synchronous, unbudgeted gate/export work in the training critical path.
- Legacy `trainer.py`/`SelfPlayGame` dependencies in the modern engine.

## 13. Phase A implementation slices

Phase A is deliberately independent of the live pipeline. It creates the
contracts that later migration steps will use.

### ENG-1 — Run spec and deterministic streams

Files: `training/engine/spec.py`, `training/engine/rng.py`,
`tests/test_engine_spec.py`, `tests/test_engine_rng.py`.

Deliverables:

- Versioned immutable run/model/search/data/gate specs.
- Strict `to_dict`/`from_dict` round-trips with unknown-field rejection.
- Canonical content hashes for provenance.
- Named/indexed deterministic RNG streams derived with SHA-256.

Acceptance:

- Same spec produces the same hash; any semantic change changes it.
- Invalid values fail at construction.
- Same seed and stream name/index reproduce; independent streams differ.

### ENG-2 — Artifact registry

Files: `training/engine/artifacts.py`,
`tests/test_engine_artifacts.py`.

Deliverables:

- Content-addressed artifact manifests with file hashes and sizes.
- Atomic artifact writes and channel publication.
- Path-traversal protection and tamper detection.
- Legacy-compatible channel reader where practical.

Acceptance:

- Identical content yields identical artifact identity.
- Channel updates are atomic and monotonic.
- Missing/corrupt/tampered artifacts are rejected explicitly.

### ENG-3 — Event log

Files: `training/engine/events.py`, `tests/test_engine_events.py`.

Deliverables:

- Versioned event envelope with run id, sequence, kind, timestamp, payload.
- Append-only JSONL writer with flush/fsync and monotonic sequence.
- Validating reader with line-numbered errors.

Acceptance:

- Append/reopen preserves sequence and payloads.
- Malformed lines and unknown fields fail with actionable errors.
- Injected clocks make event tests deterministic.

### Integration gate for Phase A

- All new tests pass on CPU without importing torch or `gambit_core`.
- No existing training module imports the new package yet.
- No production behavior changes.
- Ruff and existing CI remain green.
- Public names are documented in `training/engine/README.md`.
- A fresh process can import `training.engine` and each public contract.
- The package can be deleted without affecting the current trainer.

### Phase A rollback

Phase A is additive and isolated. Rollback is a normal revert of the Phase A
PR: the live trainer, server, data, checkpoints, and launchers do not reference
the package. No data migration or compatibility shim is required.

## 14. Execution ledger

Kept per the plan's own "one source of truth per fact" principle: every merged
slice is recorded here against the phase/workstream it belongs to, deviations
are stated with their rationale, and findings from §8–12 are marked resolved
when a merged PR fixes them. Updated as slices merge; the sections above stay
as-written so the original reasoning remains auditable.

### Merged slices

| Phase | Slice | PR | Status |
|---|---|---|---|
| A | ENG-1 run spec + RNG streams (`spec.py`, `rng.py`) | #264 | merged |
| A | ENG-2 artifact registry (`artifacts.py`) | #264 | merged |
| A | ENG-3 event envelopes (`events.py`) | #264 | merged |
| B | §9 steps 2–3: manifest-first serving + session pinning (`server/model_registry.py`, `server/model_server.py`, games schema) | #268 | merged |
| B | §9 step 1: trainer-side champion manifest publishing (`training/engine/publishing.py`) | #270 | merged |
| B | §9 step 3: registry-backed `/api/checkpoints` | #271 | merged |
| B | §4 Phase B: ONNX export channel compatibility reader | #272 | merged |
| C | §4 Phase C: `TorchLearner` — engine `Learner` protocol over the pipeline optimize math, bit-exact parity (losses `abs=0.0`, `torch.equal` parameters) | #274 | merged |
| C | §4 Phase C: `run_training` optimize loop wired through the engine `Learner` boundary (`TorchLearner` + `replay_batch_from_legacy`); fixed a `metrics`-writer shadowing bug CI caught (a58da47) | #275 | merged |
| C | §4 Phase C: injectable sampling RNG for `TrainingBuffer` (default = global numpy RNG, bit-identical, resume-safe) | #276 | merged |
| D | §4 Phase D: two-stage promotion decision behind `ladder.finalize_promotion` + ledger-record replay test | #278 | merged |
| D | §4 Phase D: arena journal event assembly behind a pure builder (`training/gate_events.py`) | #279 | merged |
| D | §4 Phase D: frozen eval-set path + caller-cached loading (`training/eval_scoring.py`) | #280 | merged |
| D | §4 Phase D: confirmation-stage replay coverage (scripted screen/confirm through the real gate wiring) | #281 | merged |
| E | §4 Phase E: shadow-mode run driver over recorded batch fixtures (`training/engine/shadow.py`) | #283 | merged |
| E | §4 Phase E: trainer-side journal→shadow bridge + smoke-run parity (`training/shadow_parity.py`) | #284 | merged |
| F | §4 Phase F: opt-in run planning CLI behind `--engine-v2` (`training/engine/plan.py`, `scripts/train_engine.py`) | #286 | merged |
| F | §4 Phase F: opt-in engine replay backend behind the legacy surface (`training/replay_backend.py`) | #287 | merged |
| F | §4 Phase F: replay selection in `run_training` + run-state RNG persistence | #288 | merged |
| F | §4 Phase F: opt-in training path behind `--engine-v2 --launch` (owner-gated) | #289 | merged |

### Recorded deviation (accepted)

The plan schedules measurement (§3.4/Phase D) and learner (§3.3/Phase C)
contracts for later phases, and §4 Phase A explicitly defers gate-evidence and
`GameBatch` schemas. PRs #265–#267 merged measurement, learner, and
orchestrator *contracts* during Phase A anyway.

Rationale: the slices are inert contracts (no production imports, CPU-only
tests, deleteable per the Phase A rollback clause), so the deferral's stated
purpose — avoiding invented parallel formats with no consumer — is only
partially triggered. The residual risk is that the `GateEvidence`/replay
schemas were fixed before their worker/producer consumers existed; if Phase D
extraction reveals a mismatch, the contract version bumps rather than the
migration reordering. Phase order for *extraction* work remains B → C → D → E
as written.

### Findings resolved

| Finding | Where | Resolved by |
|---|---|---|
| Play sessions not pinned; promotion switches NN opponent mid-game | §9 | #268 |
| Champion selection by pointer-mtime scanning | §9 | #268 (manifest-first, mtime only as legacy fallback order) |
| `champion.json` has no schema version or checkpoint hash | §9 | #268 (versioned manifests, SHA-256 verified at load; legacy pointers still unverified by design) |

### Remaining (unchanged)

Phase B is **complete** (2026-12-08): registry, manifest-first serving,
session pinning, trainer-side manifest publication, registry-backed
`/api/checkpoints`, and the ONNX export compatibility reader are all merged.
The ONNX reader surfaces worker exports only when `FSG_ONNX_MODELS` is set —
the server never guesses trainer paths.

Phase C is **complete** (2026-12-08): model/optimizer/target logic runs
behind the engine `Learner` protocol inside `run_training` (#274, #275),
and the legacy replay buffer has an injectable, determinism-tested sampler
(#276) with semantics parity-pinned to the engine twin. One deliberate
deferral: swapping the pipeline's `TrainingBuffer` storage for the engine
`ReplayBuffer` moves to Phase F — the engine buffer samples from its own
seeded stream, which would change draw sequences and resume trajectories,
so the swap is only safe behind the opt-in gate (and needs its own RNG
stream persisted in run state).

Phase D is **complete** (2026-12-09): the gate's two-stage promotion
decision, the arena journal event assembly, and frozen eval-set scoring
orchestration are extracted behind pure, parity-tested builders/functions
(#278, #279, #280), and both gate decision paths — screen-only and
screen+confirm — are replayable from recorded ledger rows (#281). Gate
evidence now travels through named boundaries; the journal/metrics output
is unchanged.

Phase E is **complete** (2026-12-09): a shadow-mode driver replays recorded
batch fixtures through the engine orchestrator state machine (#283), and
the trainer-side bridge re-expresses a real smoke run's journal and
checkpoints as a shadow fixture with parity on iteration count, game
totals, and per-iteration artifact bindings (#284). Event streams and
final state are deterministic under an injected clock; replay is
idempotent. No live training.

Phase F is **complete** (2026-12-09): the opt-in path exists end to end —
run planning + `--engine-v2` CLI (#286), the engine replay backend behind
the legacy surface (#287), replay selection in `run_training` with the
engine RNG stream persisted in run state (#288), and the owner-gated
`--launch` wiring (#289). The legacy path remains the default everywhere;
the opt-in path is exercised only by explicit flag. All six phases are
now merged. The overnight training launch is the next step, under the
owner's authorization (2026-12-08): GPU use is required, with a GPU
pre-flight smoke, CUDA + utilization verification, and confirmation of
no interference with the market-prediction workload before the run
starts.