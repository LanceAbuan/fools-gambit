# Durability & concurrency review — `fix/eval-scorer-name-shadowing`

Read-only review. No files in the repo were modified, no services or tests were run.
Lens: spool protocol, atomic state/checkpoint writes + reload verification, resume fidelity,
supervisor/worker lifecycle, SQLite WAL. Training is paused, so every "crash" below is the
ordinary one this system already experiences: `watchdog.ps1` Force-kills the trainer every time
it looks wedged, the supervisor TerminateProcesses workers on Ctrl+C, and panics inside
`gambit_core.selfplay_game` exit workers with code 1.

Counts: **1 blocker, 3 high, 2 medium, 0 low** (6 findings, ranked).

---

## 1. BLOCKER — the spool claims a game before anything durable holds it, so every trainer crash silently destroys the batch the fleet just produced

`training/rust_workers.py:526` (claim), `training/pipeline.py:886-892` (drain), `training/pipeline.py:936-945` (buffer add), `training/pipeline.py:1196-1197` (state cadence)

```python
# rust_workers.py:525-526
            games.append(record)
            os.replace(path, processed / path.name)
```

**Failure sequence**
1. Iteration N starts; `collect_from_spool` lists fresh candidates and, per record, fully reads +
   validates it, appends it to `games`, and *immediately* renames the file out of `inbox/` into
   `inbox/processed/` (line 526).
2. The caller then converts the records (`record_to_selfplay_result`, pipeline.py:920-922 — not
   wrapped in try/except), feeds them to `TrainableBuffer.add` (936-945), trains `train_steps`
   steps, and only *later* calls `save_run_state`. With `checkpoint_every_iterations=4`
   (pipeline.py:311) the state on disk can be up to 3 iterations behind, and the gate path adds a
   2-hour arena window on top (pipeline.py:1321).
3. The trainer is killed in that window (watchdog Force-kill, OOM, CUDA fault). Nothing on disk
   associates those games with the buffer: they are in `processed/`, and the only reader of
   `processed/` is the offline eval-set builder (`training/eval_set.py:206`). `collect_from_spool`
   never looks there.
4. Restart: `load_latest_run_state` restores iteration N-3's buffer, and the games from iterations
   N-2..N — minutes-to-hours of GPU self-play — are gone. No warning, no counter mismatch your
   dashboards can see (`summary.games_played` also rolled back, so the loss *looks* consistent).
   `prune_processed_games` then deletes them for real at the 20k/48h boundary (rust_workers.py:413).

Same hole with a narrower trigger: one record whose SANs don't replay (`chess.ply`/`parse_san`
raises inside `record_to_selfplay_result`, rust_workers.py:304) kills the trainer *after* the whole
batch was already claimed, so a single malformed game costs the entire iteration.

**Fix** Make the claim two-phase instead of one-shot: rename into `inbox/claimed/<name>` (or leave in
place and track a claim journal), add the examples to the buffer, and promote `claimed/` →
`processed/` only *after* `save_run_state` for an iteration that includes them returns. On startup
(or when resuming from a state older than the claim marker), re-drain `claimed/` — dedupe is
already free because the file name carries a uuid and each game can be keyed by it. Wrap the
per-record conversion so a bad record goes to `rejected/` instead of taking the trainer down.

**CONFIDENT**

---

## 2. HIGH — the champion lineage artifacts are the only durable state written non-atomically; a kill during the gate silently resets the champion and its Elo series

`training/pipeline.py:404` (`_save_checkpoint`), `training/pipeline.py:1631` (`champion.json`), `training/pipeline.py:1243` (EMA sidecar)

```python
# pipeline.py:1630-1631
    champion_file.parent.mkdir(parents=True, exist_ok=True)
    champion_file.write_text(
```
```python
# pipeline.py:404 (writes straight to `path`, the final ckpt name)
    torch.save(
```

`save_run_state` was hardened (tmp + flush + fsync + `os.replace`, resume.py:296-301) but the two
artifacts the ladder actually depends on were not.

**Failure sequence**
1. A gate fires. `_save_checkpoint` `torch.save`s directly onto `runs/<regime>/checkpoints/ckpt-XXXXXX-YYYY.pt`
   — the exact path `champion.json` will point at, and the exact path a later resume loads as "our
   own champion".
2. The trainer is Force-killed mid-write (a gate holds the trainer for ~2h; `watchdog.ps1:89` kills
   it after 40 min of log silence). The `.pt` is truncated but keeps its final name.
3. Restart: `_load_champion` catches everything and returns `None` —
   *"could not load %s; treating as no champion"* (pipeline.py:440-442) — and
   `_load_champion_pointer` returns `None` for a torn `champion.json` (pipeline.py:486-488, an
   uncaught `ValueError` becomes "no pointer").
4. `champion_model is None`, so the next gate takes the `pipeline.py:1262` branch: the new
   checkpoint is declared the *first* champion, a `kind="baseline"` ledger row is written at
   `base_elo` (800), and `champion_elo`/`champion_glicko` restart from the prior. The run's headline
   Elo series silently drops by hundreds of points while `arena.jsonl` still holds the old gates —
   `recompute_elos` will now disagree with the live series forever.
5. Worst variant: the truncated `.pt` is still the target of a *valid* `champion.json`, so the
   lineage's weights exist only in older, never-pruned files and every reader reports "no champion".

**Fix** Give `_save_checkpoint` and `_save_champion` the same helper as `save_run_state`
(tmp in the same dir → `flush`+`fsync` → `os.replace`), and verify the `.pt` reloads *before*
publishing `champion.json` for it. A truncated artifact should raise (and keep the previous
champion) rather than degrade to "no champion", which is indistinguishable from a genuinely fresh
regime.

**CONFIDENT**

---

## 3. HIGH — EMA state is not part of the resume state: it is written only at gates, un-atomically, and restored by "newest filename" with no pairing to the state that was loaded

`training/pipeline.py:1241-1246` (write), `training/pipeline.py:656-660` (restore), `training/resume.py:271-290` (payload has no EMA)

```python
# pipeline.py:1243
                torch.save(ema.state_dict(), ema_dir / f"ema-{summary.steps:06d}.pt")
```
```python
# pipeline.py:659
                ema.load_state_dict(torch.load(sidecars[-1], map_location="cpu", weights_only=True))
```

**Failure sequence**
1. The durability checkpoint branch (`pipeline.py:1196-1230`) calls `save_run_state` every 4
   iterations and then `continue`s — it never writes an EMA sidecar. Only the *gate* branch does
   (line 1241). So at any crash-resume the state is at most 4 iterations old while the EMA shadow
   is up to a full gate interval (90 min / ~20 iterations) old.
2. Restart: `sorted(paths.state.glob("ema-*.pt"))[-1]` wins regardless of which `state-*.pt`
   `load_latest_run_state` picked (it may have fallen back to the *older* state, resume.py:334).
   Weights and shadow now come from different points in time with no check.
3. `ema.update(model)` resumes with `decay` ≈ 0.999, so the exported/eval model
   (`pipeline.py:1102-1106`) stays a blend with pre-crash weights for many iterations: the fleet
   plays, and the gate judges, weights that were never actually trained to convergence. Every
   `export_model_to_onnx` call in that window publishes that blend under a fresh version number.
4. Kill during `torch.save` (line 1243, direct to the final name) leaves a truncated sidecar. On
   restart `load_state_dict` raises → the handler logs *"sidecar restore failed"* and keeps the
   `EmaWeights` constructed from the live model (pipeline.py:653) — i.e. a shadow that no longer
   averages anything, again silently, and the corrupt newest sidecar is preferred with no fallback
   to the previous one.

**Fix** Put `ema.state_dict()` (and `ema_min_iteration`) inside the `save_run_state` payload so the
shadow is atomic with and inseparable from the weights/step it belongs to; delete the sidecar path
entirely, or at minimum write it tmp+fsync+replace and only accept a sidecar whose step ≤ the
loaded state's step, falling back to older ones. Also write it from the durability branch.

**CONFIDENT**

---

## 4. HIGH — resume drops `policy_mask`, so PCR value-only rows silently become policy-training rows after every crash

`training/resume.py:191-194` (encode), `training/resume.py:213-216` (decode), `training/trainer.py:146` (default)

```python
# resume.py:213-216
    return [
        {"board_tensor": planes[i], "policy": policies[i], "value": float(values[i])}
        for i in range(values.shape[0])
    ]
```
```python
# trainer.py:146
        masks = torch.FloatTensor([float(ex.get('policy_mask', 1.0)) for ex in batch])
```

**Failure sequence**
1. The live buffer stores four keys per example, including `"policy_mask"` (pipeline.py:936-945;
   `0.0` on PCR fast rows, which also carry an all-zero policy — see rust_workers.py:324,
   `policy_mask=0.0 if ex.get("policy_masked") else 1.0`).
2. `_buffer_npz_bytes` persists only planes/policies/values, and `restore_run_state` re-adds dicts
   with those three keys (resume.py:383).
3. After a resume, `TrainingBuffer.sample` defaults every restored PCR row to mask `1.0`
   (trainer.py:146). In `policy_loss = (per_row_policy * masks).sum() / masks.sum()`
   (pipeline.py:992) each such row contributes `0` to the numerator but `+1` to the denominator.
4. With `--pcr-p-full 0.25` (scripts/launch_fleet.cmd:12) roughly a quarter of the replay buffer
   stops training the policy head and starts *diluting* the policy gradient ~25% — for as long as
   those examples live in the buffer (`buffer_size`), i.e. hours. This is a silent change in
   optimizer dynamics caused purely by a restart, and it makes resumed and uninterrupted runs
   incomparable.

**Fix** Persist the mask alongside the tensors (a `masks` fp32 vector in the same npz; restore it
into each dict, with `1.0` only for legacy blobs that lack the key). While there, assert the npz
row count matches `buffer_count` so a partial/short blob cannot restore a silently truncated buffer.

**CONFIDENT**

---

## 5. MEDIUM — the "does this state reload?" verification step can delete a perfectly good state and kill the trainer; it also re-creates the peak-memory blowup it was written to survive

`training/resume.py:303-309`

```python
    try:
        torch.load(target, map_location="cpu", weights_only=False)
    except Exception:  # noqa: BLE001 - a state we cannot reload must not evict old ones
        log.exception("[RESUME] new state %s does not reload; keeping older states", target.name)
        with contextlib.suppress(OSError):
            target.unlink()
        raise
```

**Failure sequence**
1. `save_run_state` has just built `buffer_blob` (up to ~0.5 GB for 30k fp16 examples) and written
   it; peak RSS is model + optimizer + live buffer + `examples = list(buffer.buffer)` (line 254)
   + blob.
2. The verifier `torch.load`s the *whole* new state — a second full copy of the same payload —
   purely to prove it parses. On the 32 GB / 4 GB-pagefile boxes that produced the 2026-11-27
   `_ArrayMemoryError` cascade, this is the same allocation class, just moved after the write.
3. A transient `MemoryError`/`RuntimeError` from the loader is classified as "corrupt", so the
   brand-new (valid) `state-<steps>.pt` is unlinked and the exception re-raised. The trainer dies;
   the watchdog restarts it; `load_latest_run_state` falls back one state (2 iterations + one
   claimed spool batch, see finding 1). A recoverable OOM has been converted into data loss.
4. `torch.load` with `weights_only=False` also executes the pickle — verifying by loading is the one
   operation you least want on the failure path.

**Fix** Verify structurally without materialising the payload: read the zip central directory /
`torch.load(..., mmap=True)` and check the tensor keys, or run the full load in a short-lived
subprocess with its own memory budget and treat non-`UnpicklingError`/`EOFError` as "keep the file,
retry later". Never unlink on `MemoryError`/`OSError`; unlink only on a proven-parse failure. And
free `examples`/`buffer_blob` before verifying.

**CONFIDENT**

---

## 6. MEDIUM — the watchdog force-kills the entire fleet on an instantaneous worker-count dip, and every hard kill leaks temp files nobody ever sweeps

`scripts/watchdog.ps1:110-118` vs `scripts/run_rust_workers.py:145,158`; leak sites `training/rust_workers.py:267` and `training/rust_workers.py:628`

```powershell
$workers = Get-Procs '*run_rust_workers*'
$workerCount = (Get-Procs '*rust_worker.py*').Count
if ($workers.Count -eq 0 -or $workerCount -lt $expectedWorkers) {
    ...
    Get-Procs '*rust_worker*' | ForEach-Object { Stop-Process -Id $_.ProcessId -Force ... }
```
```python
# run_rust_workers.py:145 (supervisor deliberately waits before respawning)
                    entry["next_start"] = now + args.restart_backoff
# 158: time.sleep(POLL_SECONDS)   # 5s poll, 5s backoff
```

**Failure sequence**
1. One worker panics (`MAX_CONSECUTIVE_FAILURES`, rust_worker.py:222-224) or exits. The supervisor
   sets `next_start = now + 5s` and does not respawn until its next 5s poll — so for up to 10s the
   fleet legitimately runs at `expectedWorkers - 1`.
2. A watchdog tick (every 5 min) landing in that window sees `workerCount < expectedWorkers`. There
   is no dwell/consecutive-tick requirement and no check of the supervisor's own `ALERT_FLEET`
   marker, so it Force-kills everything whose command line matches `*rust_worker*` — which also
   matches `run_rust_workers.py`'s command line, so the supervisor dies too — and relaunches.
3. `Stop-Process -Force` is `TerminateProcess`: no `finally`, no `KeyboardInterrupt`. Every
   in-flight game (sims=600, up to 200 plies, 10+ min of GPU each) is discarded, and because
   `write_game_record` stages in `inbox/.tmp-<uuid>` (rust_workers.py:267) and
   `export_model_to_onnx` stages `.tmp-model-*.onnx` (rust_workers.py:628), each kill orphans a
   ~5 MB (spool) / ~15 MB (ONNX) temp file. Every sweep is `game-*.jsonl` / `model-*.onnx`
   (rust_workers.py:368, 404, 445), so those orphans are never collected: unbounded growth on
   `D:` under exactly the disk pressure `prune_processed_games` exists to relieve.
4. In a genuine crash-loop (e.g. a model the workers cannot load) the supervisor's own
   restart-exhaustion alert never fires because the watchdog resets the fleet every 5 minutes —
   the loop is only visible in `watchdog.log`, and the fleet may never finish a single game.

**Fix** Require N consecutive ticks below target (or read `ALERT_FLEET`) before acting; kill only
the supervisor (it owns its children) via a Windows Job Object plus `CTRL_BREAK` and a bounded
graceful wait, so workers can finish or abandon the current game cleanly; launch the fleet with
`--duration-seconds`-style graceful shutdown as the normal stop path. Add a startup sweep for
`inbox/.tmp-*` and `onnx/.tmp-model-*` older than a few minutes.

**CONFIDENT** (mechanism); **SUSPECTED** on how often a tick lands in the 10s window — but the
crash-loop variant at step 4 does not depend on timing at all.

---

## Verified clean

- **Spool writes are genuinely never torn.** `write_game_record` stages `.tmp-*` in the *same*
  directory and `os.replace`s (rust_workers.py:262-269), and the reader validates schema, shapes,
  base64 length, finiteness and policy sum before claiming (rust_workers.py:164-231). No partial
  `.jsonl` can reach a reader, and a file is claimed by exactly one `os.replace`, so there is no
  duplicate-processing path (the claim is atomic even between two trainers).
- **State files are atomic and pruned correctly.** `state-*.pt` is tmp+flush+fsync+replace
  (resume.py:296-301), pruning happens only after the new file exists, `.tmp` names cannot match
  `state-*.pt`, and `_prune_state_files` keeps 2. `load_latest_run_state` refuses to silently start
  from scratch when every candidate is unreadable (resume.py:354-363) — the right call.
- **Staleness/retention logic.** `purge_stale_games` only deletes below the horizon and only above
  the 512-file high-water (rust_workers.py:369-378); `prune_processed_games`' `continue` (not
  `break`) fix for the newest-first window is correct; `prune_exported_models` protects the
  pointer's live file. Retention never deletes a file a reader is mid-way through, because readers
  hold the claimed name, not a directory scan.
- **SQLite.** WAL + `busy_timeout=5000` + `synchronous=NORMAL` under one process-wide lock and
  `check_same_thread=False` (db.py:80-94) is the documented safe pairing for this workload; every
  write path goes through `tx()` and commits/rolls back as a unit, and `persist_session` rewrites
  `moves` delete-then-insert inside that unit, so a torn session record is impossible.
  `backfill_arena` is idempotent via the UNIQUE `(ckpt, ts)` index plus the null-safe reconcile.
- **Unranked nit (not a durability issue, found in passing).** `server/engine.py:429` uses
  `getattr(sess, "finished", False)` to pick eviction victims, but `Session` has no `finished`
  attribute (it has `status`), so the predicate is always `False` and `MAX_CACHED_SESSIONS` never
  evicts anything — the unbounded-cache bug the comment at :115-117 claims to fix is still live.
  One-line fix: `sess.status == "finished"`.
