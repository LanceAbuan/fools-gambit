# 09 — Test/QA audit: would this suite have caught the four escapes?

Reviewer: test-engineering subagent (read-only). Date: 2026-11-29.
Target: `origin/fix/eval-scorer-name-shadowing` @ `2fa8b10`. The working tree moved to
`chore/ruff-zero` (`1f821aa`) during the review, so every line number below was re-verified with
`git show origin/fix/eval-scorer-name-shadowing:<path>`; two quoted lines differ by one line from
the current checkout (`pipeline.py:1097` here vs `1096` on HEAD).

Scope: `tests/*.py`, `pyproject.toml` `[tool.pytest.ini_options]`, `.github/workflows/ci.yml`,
and the modules the regression tests target.

Suite: 54 files, ~652 test functions. CI runs `uv run pytest -q` with `--workers 4` Rust tests and
ORT-gated tests self-skipping.

Severity counts: **blocker 1 · high 4 · medium 1 · low 0**.

---

## BLOCKER

### B1. The WDL class-order regression test cannot fail when the class order is wrong
**`tests/test_eval_set_class_order.py:39`** — CONFIDENT

The file exists specifically for the escape "eval scorer read p(loss) as p(true)". Its only
behavioural assertion is a *mean over one win and one loss target*, which is invariant under
inversion of the class map:

```python
assert scores["eval_mean_p_true"] == pytest.approx(0.5, abs=0.05)
```

Correct map: win→p≈1, loss→p≈0 ⇒ mean 0.5. Original buggy map: win→p≈0, loss→p≈1 ⇒ mean 0.5.
`eval_value_ce`, `eval_value_brier` and `eval_score_mae` are also symmetric on a balanced
`[1.0, -1.0]` set (CE and Brier are identical; MAE is also mean-0.5-invariant). So the test
passes on the exact code it documents, and its docstring claim — "a WIN target as near-certain
and a LOSS target as near-impossible" — is not asserted anywhere.

What slips through: any future re-inversion of `cls` in `training/eval_set.py:131`
(`cls = torch.round(1.0 - v_batch)`), and the whole class of "metrics are finite and roughly
centred" bugs. This is an assertion with no directional power, not a regression test.

**Test to add**
`tests/test_eval_set_class_order.py::test_win_and_loss_targets_read_the_right_class`
(parametrized, one target per case; keep the 3-logit stub):
- win-only set → `assert scores["eval_mean_p_true"] > 0.99`
- loss-only set → `assert scores["eval_mean_p_true"] < 0.01`
- win-only set → `assert scores["eval_score_mae"] < 1e-2` and `scores["eval_value_ce"] < 1e-2`
- loss-only set → `assert scores["eval_score_mae"] == pytest.approx(1.0, abs=1e-2)`
A re-inversion of the class map flips every one of these. Also assert `eval_n == 1` per case so a
scorer that silently drops rows cannot return a neutral mean.

---

## HIGH

### H1. The colour regression test stubs out the colour decision it is supposed to guard
**`tests/test_gate_scoring_colour.py:40`** (target: `training/ladder.py:346`, `:325-330`) — CONFIDENT

`_ScriptedArena.run()` overrides the real generator and yields a hand-written `candidate_color`
per game:

```python
def run(self, candidate_tag, champion_tag):  # type: ignore[override]
    for result, candidate_color in self._script:
        yield result, candidate_color, "game-over"
```

That pins `Arena.match()`'s aggregation (`ladder.py:395`), which is genuinely valuable — reverting
that line does fail these tests. But it leaves the *producer* of the colour unpinned:

```python
return result, ("white" if candidate_is_white else "black"), termination
```
and the evaluator swap at `:327-330` (`white_eval, black_eval = self.candidate_evaluator,
self.champion_evaluator` / reversed). Invert either and the gate scores from the champion's
perspective again — exactly the production symptom, 0.500 for a 64-0-0 result — while all three
tests here stay green. `test_training_ladder.py::test_plays_all_games_both_colors` only counts
`colors.count("white") == 2`, which an inversion does not change.

What slips through: the same bug, one layer below the tested seam. This is the "test mocks the
thing under test" pattern: the test owns the fact the bug lives in.

**Test to add**
`tests/test_training_ladder.py::test_run_gives_candidate_white_on_even_games`:
monkeypatch `training.ladder.play_match_game` with a recorder returning `("1-0", "game-over")`;
collect `(white_eval, black_eval)` per call; assert call 0 received `(candidate, champion)`,
call 1 received `(champion, candidate)`, and the yielded colours are `["white", "black", ...]` in
order. Assert by evaluator *identity* (the stubs are distinct objects), not by tag string.
Add a companion assertion in the same test: for a scripted `("1-0", "white")` + `("1-0", "black")`
pattern, `match.wins == 1 and match.losses == 1` — i.e. the white win is a candidate win and the
black win is a candidate loss.

### H2. "Stronger candidate wins the match" asserts a range that is true by construction
**`tests/test_training_ladder.py:140`** — CONFIDENT

```python
assert 0.0 <= match.win_rate <= 1.0
```

`win_rate` is `wins / games` from integer counters, so this assertion is a tautology for any
`games > 0`. The test is named for the property the gate exists to measure and asserts nothing
about it. A gate that always reports 0.500, or one that reports the champion's score, passes this
test. The dedicated scripted test (H1/B1 family) catches the literal revert, but nothing here
would catch a "constant 0.5" regression in `MatchResult.win_rate`/`decide_promotion`, and the
surrounding `test_match_result_counts` is likewise tautological (`wins + draws + losses == 4`).

What slips through: a scoring/aggregation regression that produces a plausible-looking number;
promotion maths that never promotes and never errors. This is also the test an operator would
point at as "the gate is covered".

**Test to add**
Rewrite as `test_biased_candidate_scores_strictly_above_half` using the scripted-arena style
(no real search): script 8 candidate wins in mirrored colours → `assert match.win_rate == 1.0`
and `assert decide_promotion(...) == "PROMOTE"`; script 8 losses → `win_rate == 0.0`. If a
real-search test is wanted, keep it but assert `win_rate > 0.5` against a deliberately passive
stub and mark it with a fixed seed — a range check should not be the only assertion.

### H3. The watchdog false-stall fix has no test at all, and its fleet threshold contradicts its own log
**`scripts/watchdog.ps1:82`, `:112`** — CONFIDENT (untested + condition/comment mismatch);
SUSPECTED (that the current 4-worker launcher hits the false-restart path in practice)

`test_api_trainer_liveness.py` covers the *server* hint (`gate_in_progress`), a different defect
(2026-11-21). Nothing exercises `scripts/watchdog.ps1`, which is where the false-stall restart
lives:

```powershell
if ($logAge -gt 40) { ... if ($delta -lt 2.0) { <kill trainer> } }
```
and the fleet check:
```powershell
if ($workers.Count -eq 0 -or $workerCount -lt $expectedWorkers) {
    Write-Log ("ACTION fleet degraded (... expected>={2})" -f `, $workers.Count, $workerCount, ($expectedWorkers - 1))
```

The header says "worker fleet (>= 6 of 8)" and the log line prints `expected - 1`, but the
condition requires *all* `--workers` (4 today) to be present. `run_rust_workers.py` restarts a
dead slot after a 5 s backoff while the watchdog polls every 5 min; a worker inside that backoff
(supervisor alive, one slot restarting) is `workerCount = 3 < 4` ⇒ the watchdog kills every
healthy worker and relaunches the fleet. That is the false-stall family again, now at fleet scope.
`ALERT_FLEET`, written at `run_rust_workers.py:135`, is never read by the watchdog despite the
comment saying the watchdog can see it.

What slips through: any future edit to the 40-min / 2.0-CPU-s thresholds or the fleet comparison;
the scripts are CI-invisible, and their "fix" commits (`c5576d2`, `63e4200`) added zero tests.

**Test to add**
Extract the decisions into a tiny Python module (`scripts/ops_policy.py`) and test it, or add a
Pester job (PowerShell is already on the runner for nothing else):
- `test_quiet_but_busy_trainer_is_not_restarted`: `should_restart_trainer(log_age_min=45,
  cpu_delta=3.0) is False`; `(45, 0.5) is True`; `(10, 0.0) is False`.
- `test_one_restarting_worker_is_not_fleet_degraded`: `fleet_degraded(supervisors=1,
  workers=expected-1, expected=4) is False`; `(0, 4, 4)` and `(1, 0, 4)` are True.
- `test_fleet_alert_is_read`: after writing `ALERT_FLEET`, the watchdog's log contains the alert
  and does not restart the fleet.

### H4. The eval-scoring soft-fail is guarded only by a static grep over one hand-maintained name list
**`training/pipeline.py:1097`** (guard: `tests/test_pipeline_scoping.py:96`) — CONFIDENT

```python
except Exception:
    log.exception("[EVAL] scoring failed; continuing without it")
```

`SMOKE_PROFILE` (`pipeline.py:215-229`) leaves `eval_every` at its default `0`, and the only
profile with `eval_every=1` (`NIGHT_V2_PROFILE:296`) is never run in a test — `test_training_pipeline`
only asserts its field values. Therefore `pipeline.py:1060-1097` never executes in CI, and the
bare `except` means any escape there is silent by design, as it was for days.

The new guard is structural, not behavioural:

```python
MUST_STAY_GLOBAL = {"score", "load_eval_set", "EVAL_SET_FILENAME", "decide_promotion"}
```

It catches the exact `score =` rebind (good — see clean section), but it rots three ways: a new
imported helper is not in the list; moving the eval call into a helper or a class method leaves
`run_training`'s own scope clean; and *deleting* the `score(...)` call entirely passes both tests
in the file. Nothing asserts the user-visible contract: a `{"kind": "eval"}` journal row per eval
iteration with six finite metrics.

What slips through: any non-shadowing scorer exception (shape mismatch, missing device move,
NaN), an import-time rename, or removal of the eval call. The AST test gives false confidence
that the series is alive.

**Test to add**
`tests/test_training_pipeline.py::test_eval_metrics_are_journaled_every_iteration`:
run `SMOKE_PROFILE` with `replace(eval_every=1, iterations=2)` and a written
`tmp_path/eval_set.npz` (use `build_eval_set`); then
`rows = [r for r in journal if r["kind"] == "eval"]`; assert `len(rows) == 2`,
`all(np.isfinite(r["eval_value_brier"]) for r in rows)`, `rows[0]["eval_n"] > 0`.
Add `test_eval_scorer_failure_is_not_silent`: monkeypatch `training.pipeline.score` to raise and
assert the run either raises or writes a `kind="eval_error"` row — an escape hatch that is
observable beats `log.exception` only.

---

## MEDIUM

### M1. The buffer-size resume test passes even if the lineage silently restarts
**`tests/test_training_resume.py:260`** — CONFIDENT

```python
resumed = run_training(tiny_profile(iterations=2, buffer_size=32), ...)
assert resumed.steps > 0
```

A two-iteration run from scratch also has `steps > 0`, so the assertion is insensitive to the exact
failure this fix family (2026-11-27, "never silently restart a lineage") was about. Mutate
`run_training` so a `buffer_size` change drops state and starts a fresh lineage and this test still
passes, while `test_unreadable_state_falls_back_to_older` (line 143) would not notice because it
tests a different entry point. The test name promises continuity that is never checked. The
neighbouring code already knows how to do it better: line 242 asserts
`resumed.steps == fresh.steps`.

What slips through: a resume-selection regression that silently loses ~900 iterations again; it
would show as "steps > 0", green CI, and a flat metrics series.

**Test to add**
`test_buffer_size_change_resumes_the_same_lineage`: after the first run, capture
`first = torch.load(max(runs/"scratch"/"memsize"/"state"/"state-*.pt"))["iterations_completed"]`;
then assert `resumed.resumed is True`, `resumed.steps > 0`, and the newest state's
`iterations_completed == first + 1` (the same assertion pattern as `:344`). Also assert the
checkpoint lineage key (`run_id`) is unchanged, which is what "same lineage" means.

---

## The three highest-value tests to add (in order)

1. **`test_win_and_loss_targets_read_the_right_class`** (`tests/test_eval_set_class_order.py`) —
   per-target, directional assertions. Fixes a regression test that is currently unable to fail
   for the bug it names (B1). Cheapest possible: two tiny stubs, no new fixtures.
2. **`test_run_gives_candidate_white_on_even_games`** (`tests/test_training_ladder.py`) —
   monkeypatch `play_match_game`, assert evaluator identity per colour and the yielded colour tag.
   Closes the untested half of the escape that froze promotion (H1); also kills H2's false
   confidence if the range assertion is replaced in the same edit.
3. **`test_eval_metrics_are_journaled_every_iteration`** (`tests/test_training_pipeline.py`) —
   `eval_every=1`, assert two `kind="eval"` journal rows with finite metrics. Turns the
   days-long soft-fail into a one-iteration failure and makes the AST guard redundant rather than
   load-bearing (H4).

CI note (not a separate finding, but it shapes the ranking): `.github/workflows/ci.yml:57` is
`uv run pytest -q` — no `-x`, no per-test timeout, no coverage, and the ORT/model-gated Rust tests
`importorskip` on the runner, so a green run never exercises `gambit_core.selfplay_game`, the
spool→trainer contract at full fidelity, or any ops script. All four escapes were in CPU-only
Python paths, which is why they *were* reachable by tests; the gap is assertion quality, not job
coverage. `pyproject.toml` correctly has `testpaths = ["tests"]` with no `addopts` hiding anything.

---

## Verified clean

- No repository file was modified; no tests, builds, services or training runs were started.
- **The literal gate-scoring revert is pinned.** Reverting `training/ladder.py:395` to
  `result == "1-0"` fails all three tests in `tests/test_gate_scoring_colour.py`
  (`(2,0,0)` / `0.0` / `0.5`). The dedicated file is a real regression test for the aggregation
  line — H1 is about the one layer it does not reach, not a claim that it is useless.
- **The name-shadowing guard catches its bug.** `tests/test_pipeline_scoping.py:96-106` walks only
  `run_training`'s own scope and collects `ast.Name` stores; the historical
  `score = (wins + 0.5*draws) / games` is a `Store` on `score`, which is in
  `MUST_STAY_GLOBAL`, so the exact bug fails this test. It is narrow, not wrong.
- **No shared-state or clock flakiness found in the liveness tests.**
  `tests/test_api_trainer_liveness.py` patches the scanner seam (`_scan_processes`) and the
  monotonic clock (`_now`), and an autouse fixture calls `trainer.reset_cache()` before and after
  every test; the REST assertions use a 200 s journal age against a 180 s threshold
  (`server/api/train.py:28`), a 20 s margin stamped from the same real clock, so no boundary race.
- **`tests/test_rust_workers.py` has no module-level mutable state**; every writer takes
  `tmp_path`, the spool roundtrip is bit-exact (`np.array_equal` on planes and policy), and the
  skips are explicit capability gates (missing `selfplay_game`, model, ORT dylib) rather than
  skipped assertions. The torn-JSON/truncated-tensor/NaN-value rejection cases are genuine failure
  paths, not "no exception" checks.
- **Lint gate is real for the modules under review**: `pyproject.toml`'s `extend-exclude` lists
  `training/persistence.py`, `training/server.py`, `training/stockfish_engine.py`,
  `train_server.py`, `training/critic_game.py` — `pipeline.py`, `ladder.py`, `eval_set.py`,
  `rust_workers.py` and the tests are all inside the ruff gate.
