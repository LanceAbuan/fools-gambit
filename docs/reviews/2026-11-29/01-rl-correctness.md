# 01 — AlphaZero / RL correctness review

Branch: `fix/eval-scorer-name-shadowing` @ `2fa8b10` · read-only review · training paused.
Scope read: `training/{pipeline,selfplay,trainer,model,encoder,eval_set,rust_workers,tablebase,regimes,stockfish_engine}.py`,
`gambit_core/src/{mcts,tree,selfplay,encoder,ort_eval}.rs`, `scripts/{gen_sf_labels,rust_worker,run_rust_workers,export_onnx}.py`,
plus the live run artifacts under `runs/scratch/second-light-v2/`.

Live config under review (this is what the conclusions are about): `NIGHT_V2_PROFILE`
(104-plane v2, `value_head="wdl"`, `selfplay_backend="rust_workers"`, sims=600, gate on the python
search) + `scripts/launch_fleet.cmd` (`--forced-playouts --pcr-p-full 0.25 --pcr-fast-sims 100
--soft-resign --search-batch 1`).

| # | Sev | Area | File:line | Confidence |
|---|-----|------|-----------|------------|
| 1 | BLOCKER | value target: continuous evals hard-thresholded into WDL | `training/trainer.py:59-64` (+`stockfish_engine.py:287`, `gen_sf_labels.py:138`) | CONFIDENT |
| 2 | HIGH | Rust MCTS: same leaf expanded twice inside one wave | `gambit_core/src/mcts.rs:493-529` | CONFIDENT |
| 3 | HIGH | eval metric: policy CE/top1 averaged over 68% zero-policy rows | `training/eval_set.py:118-123,151` | CONFIDENT |
| 4 | MEDIUM | eval metric: continuous value targets snapped to W/D/L classes | `training/eval_set.py:130,140` | CONFIDENT |
| 5 | MEDIUM | python self-play never anneals temperature (`max_plies`) | `training/pipeline.py:841` | CONFIDENT |
| 6 | LOW | game decided on the final ply is labelled "capped" → soft-Z, result discarded | `gambit_core/src/selfplay.rs:351,449` | CONFIDENT |

---

## 1. BLOCKER — the WDL head's hard ±0.5 label silently converts every Stockfish value target into "draw"

**File:** `training/trainer.py:59-64`; feeding code `scripts/gen_sf_labels.py:138`,
`training/stockfish_engine.py:287`; consumer `training/pipeline.py:993-999`.

**Evidence**

```python
# training/trainer.py:59-64
targets = torch.ones(values.shape, dtype=torch.long, device=values.device)
return torch.where(
    values > 0.5,
    torch.zeros_like(targets),
    torch.where(values < -0.5, torch.full_like(targets, 2), targets),
)
```

```python
# training/stockfish_engine.py:287   (what gen_sf_labels stores as `value`)
return max(-1.0, min(1.0, cp / 2000.0))
```

`gen_sf_labels.py` documents this field as *"SF's normalized evaluation (a smoother, stronger value
target than a single game result)"* and the spool carries it straight into the buffer
(`rust_workers.py:316-325`). But the value head is trained with
`cross_entropy(pred_value, wdl_targets(values))`, so the continuous number only survives if it
crosses **|value| > 0.5, i.e. |cp| > 1000**. Everything below a queen-ish advantage is labelled
class 1 (draw).

**Why it matters (measured, not assumed).** The live frozen SF benchmark
`runs/scratch/second-light-v2/eval_set_sf.npz` (120 rows, built with `build-sf`) has value quantiles
`[-0.032, 0.007, 0.031, 0.117, 0.16]` — **100% of rows map to class "draw"** under the rule above.
So (a) the ~25% SF rows in the mixture teach the value head "draw" almost everywhere, i.e. the
distillation value signal is nullified, and the head is trained to saturate to {0,1} on the only
rows where a graded answer exists; (b) MCTS consumes `p_win − p_loss`, so search Q for
"slightly better" positions is dragged toward 0 and search cannot rank small advantages; (c) the
benchmark that is supposed to detect exactly this reports every row as a correct draw
(see finding 4), so it cannot. Also bites the WP3 soft-Z rows (`gambit_core/src/selfplay.rs:453-458`)
and cursed-win/blessed-loss tablebase rows (`±0.5` fails the strict `>` / `<`).

**Fix.** Keep continuous targets and make the head fit a *distribution*: derive a W/D/L triple from
the score instead of thresholding it, e.g. win-prob with the standard logistic curve
(`w = 1/(1+10**(-cp/400))`) and a draw mass, then train with soft cross-entropy
`-(p * log_softmax(logits)).sum(-1)`. For `z`-labelled self-play rows the soft target reduces to the
exact one-hot `(1,0,0)/(0,1,0)/(0,0,1)`, so no behaviour change where the label is already decisive.
Do **not** fix this by rescaling `cp/2000` — that only moves the threshold.

---

## 2. HIGH — Rust batched search re-expands a leaf that was already expanded inline, duplicating its whole child list

**File:** `gambit_core/src/mcts.rs:493-497` (inline expansion) vs `:519-531` (batch expansion);
`:678-698` (`expand` appends unconditionally).

**Evidence**

```rust
// mcts.rs:493-498 — second selection of the SAME node inside one wave:
} else if wave_leaves.iter().any(|(_, _, id, _)| *id == node) {
    // ... do the single eval inline.
    let value = expand_leaf(&mut tree, node, &pos, cfg, evaluator);
    tree.backup(&path, value);
}
```

```rust
// mcts.rs:519-529 — the FIRST selection of that node is still queued and gets expanded again:
for (i, (path, pos, node, _leaf_path)) in wave_leaves.into_iter().enumerate() {
    let value = expand_leaf_with_logits(&mut tree, node, &pos, /* logits row */, values[i] as f64, cfg);
    tree.backup(&path, value);
}
```

```rust
// mcts.rs:690-697 — no guard:
for (i, (_, m)) in legal_pairs.iter().enumerate() { ... tree.push_child(node, Some(*m), prior); }
tree.node_mut(node).expanded = true;
```

The inline path marks the node expanded and creates its children; the queued entry is *not* removed,
so the batch loop calls `expand()` on that node a second time and appends a **duplicate copy of
every legal child** (same move, same prior, separate visit counters).

**Why it matters.** It is reachable whenever `batch_size > number-of-leaf-candidates-in-wave`, which
is the normal case: with 32 legal root moves and `--search-batch 32`, the first wave fills 32 distinct
children and then every further selection in the wave collides (all children carry pending=1), so the
duplicated-subtree case fires in wave 1. Consequences: the tree below duplicated nodes is split across
twin child lists with identical priors, so (i) Q values for those subtrees are estimated from ~half
the simulations the budget intended, (ii) later descents waste sims re-visiting a twin, and (iii) the
`num_simulations` budget no longer buys the depth it claims. The exported root visit distribution is
not corrupted (root children are unique), so this degrades *strength/efficiency* silently, not the
targets — which is why nothing has caught it. The only test that looks like it covers this,
`mcts.rs:942-953 sequential_mode_is_batch_one_reduced`, builds `cfg` with the **default**
`batch_size: 1` and then overrides `batch_size: 1`, i.e. it compares batch-1 with batch-1 and never
exercises a wave; `wave_batch_sums_and_is_deterministic` (`:915-939`) only asserts
`sum(visits) == 32`, which duplicates also satisfy.

**Fix.** Never expand a node twice: guard the expansion
(`if tree.node(node).expanded { /* keep batch value for backup only */ } else { expand_leaf_with_logits(...) }`),
or, better, on the collision remove the earlier `wave_leaves` entry for that node and back *that*
path up with the inline value, so each node is expanded exactly once per wave. Then add a real parity
test (`batch_size=4` vs `=1`) that asserts tree shape/child counts, not just the visit sum.

---

## 3. HIGH — the frozen eval set averages policy CE and top-1 over rows that have no policy target

**File:** `training/eval_set.py:118-123` (accumulation) and `:151` (denominator).

**Evidence**

```python
# eval_set.py:120-123
policy_ce += float(-(t_batch * log_p).sum(dim=-1).sum().item())
policy_top1 += float((out_p.argmax(dim=-1) == t_batch.argmax(dim=-1)).float().sum().item())
...
# eval_set.py:151
n = max(total, 1)
```

PCR fast rows are shipped with `policy` all-zero and `policy_mask=0.0` (`gambit_core/src/selfplay.rs:399-400`,
`rust_workers.py:324`); the *training* loss correctly drops them
(`training/pipeline.py:991-992`), but the scorer does not. Measured on the live set:

```
runs/scratch/second-light-v2/eval_set.npz  n=2048
zero-policy rows 1386 (67.7%)   nonzero-policy rows 662 (32.3%)
```

**Why it matters.** For a zero target `-(0 · log_p).sum() == 0`, so 68% of the series is a constant 0:
the logged `eval_policy_ce` (the `[EVAL] iter … policy_ce` line the team quotes, e.g. "1.08 → 1.95"
in `pipeline.py:279`) is a ~0.32× scaled version of the real CE, and `eval_policy_top1` is polluted by
1386 rows that can essentially never be "correct" (`argmax` of an all-zero target is index 0). Worse,
the dilution factor is a property of the *set*, not the model: `eval_set_sf.npz` has 0% masked rows and
`eval_set_sf_decisive.npz` 49.7%, so the three eval sets are not on the same scale, and a future
`pcr_p_full` change silently moves every policy number without any quality change. The `n=2048`
printed in the log is also not the number of scored policy rows.

**Fix.** For policy metrics filter `t.sum(-1) > 0` (report `eval_policy_n` separately); keep all rows
for value metrics (their targets exist). While here: this set is drawn from the same spool the model
trains on, so it measures self-consistency, not held-out strength — the SF-built set is the honest one.

---

## 4. MEDIUM — the value metrics score continuous targets against a class that was derived from them

**File:** `training/eval_set.py:130` and `:140` (inside the `value_head == "wdl"` branch).

**Evidence**

```python
cls = torch.round(1.0 - v_batch).long().clamp(0, 2).to(device)
...
expected = probs[:, 0] * 1.0 + probs[:, 1] * 0.5
actual = (2.0 - cls.float()) * 0.5
```

**Why it matters.** `v_batch` is `example["value"]`, which for SF rows is `cp/2000` and for WP3
ply-capped rows is the search's own `root_value` (`selfplay.rs:453-458`) — not a game result. Rounding
it to a class and then scoring `|E[score] − (2−cls)/2|` against the rounded class means
`eval_score_mae` can only ever compare against `{0, 0.5, 1}`: on `eval_set_sf.npz` every row is
class 1, so `value_ce` = "−log p(draw)", `mean_p_true` = mean p(draw) and `score_mae` = |E[score]−0.5|.
Those three numbers are reported as value *accuracy* (and are the ones used to pick the value
configuration), yet they carry no information about whether the net ranks a +0.6 edge above a +0.2
edge. This is the measurement twin of finding 1: the label pipeline and the metric pipeline share the
same threshold, so neither can see the other's defect.

**Fix.** Score the expectation directly (`E[score] = p_win + 0.5·p_draw` vs `(v+1)/2`) as
`score_mae=mean|E[score]−(v+1)/2|`, and either fit a soft WDL distribution (finding 1) to report
`value_ce`/Brier against probabilities, or report log-loss against the true one-hot only on rows whose
label *is* a game result (`|v|∈{0,1}`), with the soft-Z/SF rows scored separately as calibration.

---

## 5. MEDIUM — the python self-play path samples at τ=1.0 for the entire game (never anneals)

**File:** `training/pipeline.py:841` (used by every `DataProvider`, incl. `SFGamesProvider`).

**Evidence**

```python
temperature_plies=profile.max_plies,  # sample throughout a smoke game
```

**Why it matters.** `SearchConfig`'s own default is `temperature_plies=30` (`selfplay.py:1337`) and the
rust fleet uses `--temperature-plies 30` (`launch_fleet.cmd`), so the two backends disagree about the
sampling schedule. This line is unconditional, not smoke-only: any `python`-backend run (NIGHT,
SF-games/curriculum regimes, and the `SelfPlayProvider`) plays its last 170 plies from a τ=1.0 sample
of the visit distribution instead of argmax. That produces materially weaker, higher-entropy games —
harmful twice over for the SF regimes, whose whole point is *opponent/position quality* — and makes
python-generated data non-comparable with rust-generated data for the same profile. The live
`night-v2` run dodges this only because it drains the rust spool; the comment implies a deliberate
smoke-only choice that the code does not implement.

**Fix.** Make it a profile/regime field (`temperature_plies: int = 30`) and set
`temperature_plies=profile.max_plies` only in `SMOKE_PROFILE` (or delete the override and keep the
`SelfPlayConfig` default).

---

## 6. LOW — a game decided on the final ply is classified "capped" and all its value targets become soft-Z

**File:** `gambit_core/src/selfplay.rs:351` (only early break sets `termination`) and `:449-458`.

**Evidence**

```rust
for ply in 0..params.max_plies {
    if mcts::is_game_over_claim_draw(&cur, &history) { termination = "game-over"; break; }
    ...
}
let capped = termination == "max-plies";
let value: f32 = if capped { root_value } else { let z = if white { ow } else { -ow }; z as f32 };
```

Game-over is only detected at the *top* of the next iteration, so a mate/stalemate/claim delivered by
the last allowed ply (`ply == max_plies-1`) exhausts the loop with `termination == "max-plies"`. Every
example of that game is then labelled with its own per-ply in-search estimate instead of `z`, even
though `outcome_white(&cur)` just computed the real result and `result_string` reports it. The python
path does not have this bug (it recomputes the outcome after the loop, `selfplay.py:1554`).

**Why it matters.** It discards the only ground-truth signal in games that ended decisively, and it
does so precisely at the ply cap where the value head is most likely to be over-confident; it also
makes `result` (in the spool record) and the value targets of that record disagree. Low frequency
(only ply-200 finishes), hence LOW, but it is a one-line fix.

**Fix.** After the loop, before computing `capped`, re-test the final position:
`if termination != "game-over" && mcts::is_game_over_claim_draw(&cur, &history) { termination = "game-over".to_string(); }`.

---

## Verified clean (what I actually checked and found correct)

Targets / signs
- Terminal value is side-to-move mated = −1.0, everything else 0.0, in both engines
  (`selfplay.py:935-944`, `mcts.rs:203-209`); game outcome is converted to the mover's perspective
  (`finalize_game_examples`, `selfplay.py:1442-1450`; rust `selfplay.rs:456`), and
  `game_outcome`/`outcome_white` compute mate/white-perspective correctly.
- Negamax backup flips the sign at every ply and PUCT exploits `−child.value_mean`
  (`selfplay.py:1060-1065,1104`; `tree.rs:171-181`, `mcts.rs:589-605`); the root value is therefore
  the root mover's perspective (`value_mean` over `(-1)^depth`-weighted leaf values) — I re-derived it.
- Policy target is the *raw* normalized visit distribution regardless of sampling temperature
  (`selfplay.py:1516-1518`, `selfplay.rs:398-404`), and move sampling is ∝ `N^(1/τ)` with τ≤1e-6 →
  first-argmax (`selfplay.py:1311-1327`, `mcts.rs:712-746`) — matches AlphaZero, and the rust
  tie-break mirrors python's `max` (first max wins).
- Root Dirichlet: α=0.3, ε=0.25, drawn only with ≥2 legal moves, mixed **after** legal-move-only
  softmax, and priors are indexed in python-chess legal-move order in both engines
  (`selfplay.py:1123-1139`, `mcts.rs:678-696`).
- PUCT form: `Q + c·P·sqrt(N_parent)/(1+N_child)`, `c=1.5`, FPU=0, no root reuse, fresh tree per ply,
  forced-playout quota `sqrt(k·P·N)` and target pruning that leaves the best child untouched
  (`selfplay.py:1014-1030,1067-1111`, `mcts.rs:556-576,607-641`).
- WDL class order (0=win, 1=draw, 2=loss) is consistent across `trainer.wdl_targets`,
  `model.value_head_scalar` (`model.py:288-291`), `ort_eval::wdl_scalar` (`ort_eval.rs:112-117`) and
  `eval_set` (`eval_set.py:126-130`); ONNX exports raw 3-logits and Rust applies the softmax before
  `p_win−p_loss`, so the search sees the same scalar as PyTorch.

Encoding / history
- 73×64 encoding round-trips for both colors incl. real underpromotion planes; `decode_index` rejects
  the knight/queen-like wrap cases via `move in board.legal_moves` (`encoder.py:244-305`).
- v2 (104-plane) prefix rule holds (`encoder.py:409`), deep history is newest-first in both encoders
  and *both* pad short non-empty histories with the start position (`encoder.py:404-428`,
  `encoder.rs:236-261`); repetition planes are prior-occurrence-only, same cap/normalization.
- History is truncated to 7 in every place it is produced or consumed — `gen_sf_labels.py:97-102,145-146`
  (the 2026-11-28 fix is present and correct), `encoder.v2_history_from_stack`,
  `ort_eval.rs:294-301`, `selfplay.rs:411`.
- Training-time eval and example-recording use the *same* derivation for the same board
  (`encode_state_v2`, `selfplay.py:1524`), and the gate deliberately stays on the python search because
  the rust arena bridge is history-free (`pipeline.py:341-346`) — that divergence is documented and
  correct.
- SF rows are mover-perspective (`gen_sf_labels.py:114-117`) and weak-side plies are masked
  (`:118-129`), so no weak-opponent policy gradient.

Loss / data plumbing
- Policy-mask is honoured in the loss (`pipeline.py:991-992`) and round-trips through the spool
  (`rust_workers.py:324`); value rows are never masked.
- Uniform replay sampling over a bounded deque, no staleness leak within a batch
  (`trainer.py:135-147`); spool drain caps games at ~3 iterations of weight-version stride and workers
  hot-reload only between games (`pipeline.py:868-872,1128-1131`).
- Tablebase override is side-to-move WDL and only replaces `value` (`tablebase.py:50-62`,
  `rust_workers.py:306-325`).
- Checkpoints/gate/export all use the same EMA snapshot once warm (`pipeline.py:1102-1106,1201,1237,1322`),
  so the weights producing data, the weights being gated, and the weights being resumed are not
  silently different.
