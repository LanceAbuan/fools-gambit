# 06 — Measurement science review

**Repository:** `D:\github repos\TheFoolsGambitPython` · **Branch:** `fix/eval-scorer-name-shadowing` (HEAD `2fa8b10`)
**Reviewer persona:** measurement scientist. Read-only: I read source and data (`data/arena.jsonl`, `data/metrics.json`,
`runs/scratch/champion.json`, `data/gate_matches.log`, `data/*.jsonl` journal, `runs/**/eval_set*.npz` metadata) and replayed
the ledger's own rating rules in a throwaway script under `D:\temp\opencode`. Nothing in the repo was modified; no tests,
matches or services were run.

**Working-tree note:** four files outside this review's focus (`gambit_core/src/mcts.rs`, `gambit_core/src/selfplay.rs`,
`server/journal.py`, `tests/test_ws_journal.py`) were modified by another process *during* the review. No finding below
depends on them; line numbers elsewhere are as of `2fa8b10`.

**Question I was asked to answer:** can the current instrument tell us whether the lineage is improving?

**Answer: no — and it currently reports the *opposite* of what the data supports, with more confidence than the data allows.**
The gate is a 0.55 threshold over a 16-game match that is typically 50–87 % draws (often 100 %); the Elo it feeds discards
the game count; the served champion has five mutually incompatible ratings; the reigning champion's rating was typed in by
a script. Every one of those is individually fatal to a trend claim, and they compound.

| # | Severity | Finding | File:line |
|---|----------|---------|-----------|
| 1 | **blocker** | The 0.55 threshold is a 6–36 % false-positive test (25 % at the gates that actually promoted) and its RD guard can only reject matches of ≤4 games | `training/ladder.py:276`, `:63-71` |
| 2 | **blocker** | The Elo update discards `games`: a 64-0 and a 1-0 earn the same +16, so the charted series has zero resolution | `training/ladder.py:455`, `training/ledger.py:136`, `training/pipeline.py:1351` |
| 3 | **blocker** | The reigning champion's rating was fabricated by a script that bypasses the gate | `scripts/promote_from_match.py:79`, `:94` |
| 4 | **high** | Censored games (200-ply cap) are scored as draws and counted as rating information; rows are aggregates only | `training/selfplay.py:1734`, `training/ledger.py:41-72` |
| 5 | **high** | `metrics.json` is a chimera of three writers with `None`-filtered merges — five different champion numbers on one endpoint | `training/ledger.py:212`, `training/pipeline.py:1442-1456` |
| 6 | **medium** | The frozen eval set is self-referential, has no interval, and is about to become the headline "progress" series | `training/eval_set.py:163-185`, `:87-160` |

Counts: **3 blocker, 2 high, 1 medium, 0 low.**

---

## 1. BLOCKER — the promotion rule has no false-positive control, and its sample-size guard cannot bind

**`training/ladder.py:276`** (the only operative promotion path in this run)

```python
if match.win_rate >= config.promote_win_rate and candidate_rating.rd <= config.promote_rd_cap:
    return PromotionDecision(promote=True, reason="threshold_with_rd_ok", **common)
```

**The threshold is not a 5 % test — it is a 6–36 % test, and 25 % at the gates that actually promoted.** From
`data/arena.jsonl` (64 rows with `games > 0`):

- 32 rows are **100 % draws** (score exactly 0.500) — zero information, never promoted, but every one of them is still
  rated as a full Glicko period (see finding 4).
- 49 of 64 rows have **≤4 decisive games**; the modal gate is 16 games with 12–14 draws. With the draw count fixed, the
  false-positive rate under equal strength is `P(wins ≥ 8.8 − draws/2)`: **0.36** at 8 draws, 0.31 at 12, 0.125 at 13,
  and **0.25** at 14 draws (both decisive games must be won).

Every promotion in the modern series was decided by 2–4 decisive games:

```
ckpt-000480-0141  g16 W2  D14 L0  decisive 2   promoted  (α = 0.25)
ckpt-001536-0482  g16 W3  D13 L0  decisive 3   promoted  (α = 0.125)
ckpt-002016-0642  g16 W2  D14 L0  decisive 2   promoted  (α = 0.25)
ckpt-000864-0269  g16 W3  D12 L1  decisive 4   promoted
```

For the two-decisive-game gates, clearing 0.55 requires both decisive games won: **P = 0.25 when the two nets are exactly
equal strength**. That is the type-I error of the rule as configured. The ladder ran **51 sixteen-game gate events** in
this run, so even under a strict null the expected number of false promotions is ~6–12. This is a
selection procedure, not a measurement: the champion is the maximum of many noisy trials, and the promoted checkpoint's
*measured* rating is biased upward by construction (winner's curse), so the next gate necessarily shows apparent decline.
That is exactly the observed shape: `runs/scratch/champion.json` 824.4 → `data/metrics.json` 811.2.

**The RD cap does nothing.** The design's own rationale (`training/ladder.py:63-66`):

> `promote_rd_cap=150 admits exactly the 16-game gates the ladder plays (a fresh candidate lands at RD ~ 122 after 16 games; an 8-game gate fails at ~ 162), so the §5.1 fallback stays operative at the current match size while sub-gate smoke matches can no longer promote on noise.`

Both numbers are wrong, and the conclusion inverts. Running the repo's own `training.glicko.rate_player` against the
observed champion record (`r=1468.2, rd=47.5`, from `data/metrics.json`) gives:

| games | RD after one period | passes `rd <= 150`? |
|------:|--------------------:|:-------------------:|
| 4 | 157.5 | no |
| 5 | 143.8 | **yes** |
| 8 | 117.5 (claimed ~162) | **yes** |
| 16 | 85.5 (claimed ~122) | **yes** — matches the ledger's observed 85.0–85.4 |
| 32 | 61.4 | yes |
| 64 | 43.8 | yes |

So the guard admits **any match of ≥5 games**. A 5-game match won 5-0 promotes. The gate has no minimum sample size.

**SPRT cannot rescue it at this sample size.** The test and its bounds are correct, but the gate is 75× too short.
`training.sprt`'s own `expected_games_to_accept` says SPRT [elo0=0, elo1=10], α=β=0.05 accepts a true **+20 Elo** in
**≈1,190 games** at a 50 % draw rate (2,370 at 0 % draws) — and ≈3,550 games to accept at its own elo1 of +10. The gate
stops at 16. So SPRT never fires, the threshold *is* the gate, and the threshold is noise-dominated.

The gate's own honesty report already says this and is ignored. For `gate_index 946` the journal records

```
"honesty": {"expected_score": 0.8665, "games": 32, "min_significant_score": 1.0769, ...}
"arena_result": {"promoted": true, "win_rate": 0.8438, "decision": {"reason": "threshold_with_rd_ok"}}
```

`min_significant_score = 1.0769` means *no* result over 32 games could have cleared the honesty bar, and the same event
promoted. (The honesty figure is itself computed from the same overconfident Glicko difference it is meant to check —
candidate `r = 1795.2` from one 32-game period — so the two defects amplify: the instrument declares its own reading
unreliable and then acts on it.)

**Fix.** Remove the OR: the threshold fallback must not promote. Either (a) an SPRT that is actually runnable
(`elo1 ≈ 20–40`, α=β=0.05, per-game play, ≥600 pairs — finding 6/§Recommendation), or (b) a fixed-N test with a
pre-registered α and a *hard* floor `games >= N_min` (not an RD proxy) plus a decisive-game floor (`wins+losses >= 40`).
Publish the per-gate type-I error in the journal next to the verdict so a promotion is never read as magnitude.

*CONFIDENT* (rule text, draw counts, promoted rows, and the RD table are all from the repo's own files and its own
`rate_player`).

---

## 2. BLOCKER — the Elo update discards the game count, so the charted series has no resolution

**`training/ladder.py:454-455`**

```python
expected = 1.0 / (1.0 + 10.0 ** ((champion_elo - candidate_elo) / 400.0))
delta = k_factor * (match.win_rate - expected)
```

`delta` is `K × (match score − expected)` with `K = 32` **per match**, never `games` times that. Elo's update is
`K · Σ(score_i − E_i)` over the `n` games of the period; collapsing the sum to a single aggregate score throws away `n`.
Consequences:

- A **64-game 64-0** result and a **1-game 1-0** result both earn the same `+16.0`. Information content differs by 64×;
  the rating moves by the same amount.
- Because `candidate_elo` is always the provisional `base_elo = 800` (`training/pipeline.py:1351-1353`:
  `update_elo(provisional_elo, champion_elo, match, ...)`) and the champion hovers near 800, `expected ≈ 0.5` at every
  gate, so every update is `32 × (score − 0.5)`, bounded to **±16 Elo**. The metric's entire dynamic range is smaller
  than one gate's own uncertainty.
- The observed proof: `data/metrics.json` rates 55 checkpoints from 792.0 to 814.5 — a **22.5-Elo band** for a run of
  31,618 self-play games. My replay of `recompute_elos` over `data/arena.jsonl` (same base, same K) now spans
  777.1–815.7 (**38.5 Elo** across 56 rated checkpoints) after the 64-0 row dragged the previous champion down by 16.

What one 16-game gate can actually resolve: with 12 draws and 4 decisive games, `sd(score) = 0.0625` and the 95 % CI on
the score is ±0.1225, i.e. an Elo point estimate of +44 with a 95 % interval of roughly **−42 to +135**. A 16-game match
cannot distinguish +44 from 0, yet it moves the displayed series by ≤16.

The same defect is in the replay used by the server path (`training/ledger.py:132-138`), so `elo_by_regime`
(`server/arena.py:58`) inherits it.

**Fix.** One update per *game*: `delta = K · Σ_i (s_i − E_i)` (or an IRLS/MM fit over the whole ledger, which is what a
rating series should be), and report `delta` with a CI. Replace the fixed 800 base with an explicit frozen anchor whose
rating is defined as 0 by construction (see §Recommendation), and never present a ±16-step random walk as a trend.

*CONFIDENT* (arithmetic is in `training/ladder.py:445-456`; the 22.5/38.5-Elo ranges are read/replayed from the repo's
data).

---

## 3. BLOCKER — the reigning champion's rating and Glicko record were fabricated by a script

**`scripts/promote_from_match.py:79`**

```python
cand_elo, _champ_after = update_elo(champ_elo, champ_elo, match, 32.0)
```

Passing the champion's Elo as *both* ratings forces `expected = 0.5`, so even without the finding-2 defect this can only
produce `32 × (score − 0.5)`. For the 64-0 match that is **+16 → 824.4** — while the match's own evidence is a Wilson
lower bound of 64/64 = 0.9434, i.e. **+489 Elo**. The published number understates the measured result by a factor of ~30
*and* is not derivable from the match.

**`scripts/promote_from_match.py:93-94`**

```python
"elo": round(cand_elo, 1),
"glicko": {"r": round(champ_elo + 400.0 * (score - 0.5), 1), "rd": 60.0},
```

`r` is a linear rescale of the match score, and **`rd: 60.0` is a literal** — not the output of `rate_player`, which gives
43.8 for 64 games and 85.5 for 16 (finding 1). That number is written to `runs/scratch/champion.json`, copied into
`data/metrics.json` (`elo`, `win_rate: 1.0`) and appended to the ledger as `"kind": "gate-manual"`,
`"glicko_rd": 60.0` — i.e. it enters the replayable record as if it were measured.

The script also bypasses the gate entirely: no `decide_promotion`, no SPRT, no openings, no journal event, no per-game
record, no sims/parallel provenance, and `--min-score 0.55` applied to a *post-hoc, hand-picked* match. The docstring is
right that "inventing an Elo for a pointer is exactly the fabrication the review flagged"; the code then does it one field
over.

Note the run that produced it: `data/remeasure_corrected.log` ends
`[gate-verify] DONE in 31.6 min: 64W-0D-0L over 64 games (score 1.000)` followed by **`[gate-verify] FAIL`** — the tool's
own acceptance check (≤15 min) rejected the evidence, and the promotion used it anyway.

**Fix.** Delete the hand-rolled update. Route manual promotions through the same estimator as the gate
(`update_match_pair` / `decide_promotion`), require the same pre-registered N, record `games/wins/draws/losses/openings/
sims/max_plies/parallel` in the row, write a journal `kind="arena"` event, and refuse the promotion if the verifying tool
returned non-zero. Never write a literal RD.

*CONFIDENT* (code is as quoted; `champion.json` carries `"r": 1008.4, "rd": 60.0`; `arena.jsonl` carries the matching
`gate-manual` row).

---

## 4. HIGH — censored games are scored as draws and counted as rating information; rows are aggregates only

**`training/selfplay.py:1731-1734`**

```python
    result = board.result(claim_draw=True)
    if result == "*":
        result = "1/2-1/2"  # capped games score as draws (arena aggregation)
```

`max_plies = 200` (`training/selfplay.py:1657`, `ArenaConfig` default). A game that reaches the cap is not a draw; it is a
**censored** observation. Scoring it ½ pushes every measurement toward 0.500 by an amount that depends on the ply cap and
on how long the stronger side needs to convert — precisely the quantity we are trying to measure. `docs/TODO.md:93`
already lists this as open, and `docs/TODO.md:99-101` records that "game lengths doubled (35-173 → 127-200 plies)", i.e.
the cap is now frequently active.

The ledger cannot reveal this: `LedgerEntry` (`training/ledger.py:41-72`) stores only `games/wins/draws/losses`. There is
no `termination`, no per-game result, no `openings` in the ledger row (openings exist only in the journal), so a consumer
of `arena.jsonl` cannot tell a 200-ply adjudication from a stalemate, cannot recompute a decisive-only score, and cannot
audit colour balance. The draw column is doing double duty as "no result" and "capped".

This also inflates confidence downstream: 32 of 64 rows are 100 % draws, and Glicko counts each as 16 real results. That is
how `data/metrics.json` arrives at `"champion_glicko": {"rd": 35.11}` — a claimed ±35-point error bar built mostly from
games that contained no strength information. The honest 95 % score interval for a 16-game gate is ±0.12 (≈ −45…+135 Elo
around a +44 point estimate).

**Fix.** Record `termination` per game (and a per-game list in the ledger row or a sidecar). Score capped games as a
distinct outcome: either exclude them from the score and the rating update, or fit a censored/ordered model. Report
`decisive = wins + losses` next to every score, and gate on it (finding 1). Recompute the champion Glicko from decisive
games only, or publish no RD at all.

*CONFIDENT* on the mechanism and the aggregate; the mixed model of *why* each specific game hit 200 plies is *SUSPECTED*
(the logs do not carry per-game termination).

---

## 5. HIGH — `metrics.json` is a chimera: five champion numbers on one endpoint, none traceable to a match

**`training/ledger.py:212`** (the merge rule that makes staleness permanent)

```python
merged.update({k: v for k, v in metrics.items() if v is not None})
```

`None` means "no claim" by design (F-5: a held candidate's `elo` is `None`). Dropping `None` on merge means a writer can
never *retract* a value — the previous match's number survives a later match that declined to claim one. Combined with
three independent writers of the same file (`training/pipeline.py:1442-1456` via `MetricsWriter`,
`scripts/promote_from_match.py:131-141` raw read-modify-write, `training/persistence.py:18`), last-writer-wins operates
*per key*, not per document.

Current state of `data/metrics.json` for one champion, one endpoint (`GET /api/metrics`):

| key | value | provenance |
|---|---|---|
| `elo` | 797.418 | trainer's live lineage elo (journal `gate_index 946`) |
| `checkpoints["ckpt-097632-31284"]` | 811.2 | `recompute_elos` replay |
| `champion` | `ckpt-097632-31284` | trainer |
| `win_rate` | 1.0 | **no gate matches it**: the champion's own last gate scored 0.8438, and no journal `kind=arena` row has 1.0 — it is the manual 64-0 match's score, still published beside a different champion |
| `champion_glicko.r` | 1468.23 | live incremental Glicko |
| `glicko["ckpt-097632-31284"].r` | 1795.2 | `recompute_glickos` replay |
| `runs/scratch/champion.json` | `elo 824.4`, `glicko r 1008.4, rd 60.0` | `promote_from_match.py` |

So the served champion is simultaneously 797.4, 811.2 and 824.4 Elo, and 1468 / 1795 / 1008 Glicko — a 327-point spread
between two Glicko values for the *same checkpoint in the same file*. Worse, the client's `bestKnownElo()`
(`web/src/lib/api/http.ts`) takes the **max over `elo_by_regime`**, i.e. over the replay map only: it advertises
**815.7 (rendered "816") for `ckpt-093504`**, a *fourth* number that matches neither `champion.json` (824.4), nor
`metrics.elo` (797.4), nor `metrics.checkpoints[champion]` (811.2). The number the player sees is derived from a different
estimator than the number the ops dashboard sees.

`champion_glicko` and `glicko[champion]` diverge because one is the live chain and one is a full replay, and there is
nothing in the payload that says which estimator produced which. That is a traceability failure before it is a bug.

**Fix.** One writer owns `metrics.json`. Every number in it is an object, not a scalar:
`{value, estimator, run_id, checkpoint, match_ts, games, decisive, ci95, anchor}` — and a value with no match reference is
not served. `MetricsWriter.update` must accept explicit `retract` (or write `null` through), and the replay-derived maps
must be namespaced (`elo_replay`, `glicko_live`) rather than merged into the same key space. Delete the `win_rate`/
`champion`/`elo` triple from scripts and make them read the trainer's document.

*CONFIDENT* (all seven numbers are read directly from the two files; the merge rule is as quoted).

---

## 6. MEDIUM — the frozen eval set cannot answer "is it improving" either: self-referential, no interval

The shadowing bug is fixed (`7d9710e`, `training/pipeline.py:1060-1093` now scores every iteration, with an AST guard test
in `tests/test_pipeline_scoping.py`). Good — but the series it restores is not a strength series:

**`training/eval_set.py:163-185`** builds the set from the run's **own** replay buffer (`build_from_run` → newest
`state-*.pt` → `buffer_npz`). The module says so itself:

> `the self-play-built set is biased toward whatever model generated it` (`training/eval_set.py:198-199`)

So `policy_ce` on that set measures *fit to a snapshot of the model's own policy*, which rises monotonically as the model
distils itself and can rise while strength is flat or falling. `docs/TODO.md:391-393` states the contradiction plainly:
"champion 002016 policy_ce 1.433 … vs latest 096960 0.925 / 15.0 % … the net fits its own distribution far better while
the head-to-head says equal strength". A metric that improves while the head-to-head is flat is not a progress metric; it
is a distillation loss.

Additionally `score()` (`training/eval_set.py:87-160`) returns **point estimates only** — no per-position dispersion, no
bootstrap, no paired comparison against a previous checkpoint. Even on a good set, a bare `policy_ce` difference cannot be
distinguished from sampling noise; with `n = 2048` temporally-correlated positions the effective n is smaller still
(systematic stride sampling, `training/eval_set.py:60-66`, does not de-correlate).

Three different sets exist with different target distributions
(`runs/scratch/second-light-v2/eval_set.npz`, `eval_set_sf.npz`, `eval_set_sf_decisive.npz`), and
`docs/TODO.md:366-371` records that the neutral one was 75 % draws and therefore measured draw-bias, and
`docs/TODO.md:380-384` says it must be rebuilt before any cross-lineage value comparison. Nothing records which set a
given journal `kind=eval` row was scored against.

**Fix.** Build the eval set **once, from a neutral source** (strong-side-only Stockfish labels with an outcome-class
balance target), pin its SHA-256 in every `kind=eval` row, and report `Δ(<candidate>, <anchor>)` with a paired bootstrap
CI over positions. Label it explicitly as "policy imitation error", never as strength. Strength claims stay with the
match series (§Recommendation).

*CONFIDENT* on the self-reference and the absence of intervals; *SUSPECTED* on how much of the reported `policy_ce` gain
is pure self-distillation (that needs the neutral set to resolve — which is the point).

---

## Recommendation — the one regime that answers "is it improving" with a CI

**Regime: a fixed-N, pre-registered, colour-mirrored paired match against a frozen anchor — never against the reigning
champion.**

Concretely:

1. **Freeze an anchor** checkpoint and define it as Elo 0 by construction. It never changes for the lifetime of the
   series (e.g. `ckpt-002016-0642`). Every milestone candidate plays *that* opponent, so points are comparable across
   time; today each gate plays a different, recently-changed champion, which is why the series cannot be a trend.
2. **N = 1200 games = 600 colour-reversed pairs**, each pair from the *same* seeded opening FEN (`training/openings.py:92-103`
   already produces exactly this set), 96 sims, fixed `max_plies`, 8-way parallel, `sprt_early_stop=False`.
3. **Score the pair difference**, not the aggregate: `d_i = s_i(white) + s_i(black) − 1` per opening, estimate
   `mean(d)` with a paired bootstrap (or paired t) CI, convert to Elo around 0. Pairing removes most opening variance and
   is the only way 1,200 games buys what 2,400 unpaired games buy.
4. **Report the interval, not the point.** `1200` games at 50 % score gives a 95 % CI half-width of
   `1.96·0.5/√1200 = 0.028` score ≈ **±20 Elo**. That is the first number in this repo that would be a legitimate
   statement about the lineage.
5. **Cost:** measured throughput is ~30 s/game (`data/gate_matches.log`: 64 games in 31.6 min; 32 games in 16.5 min at
   parallel 8), so **1,200 games ≈ 10 GPU-hours**. Run it at milestones (every ~5,000 steps or ~24 h), not every 20 min.
   To *detect* +20 Elo with 80 % power at α=0.05 needs ~2,400 games (~20 h) — 1,200 gives a usable trend CI, and two to
   three milestones then show whether the CI excludes 0.
6. **Keep SPRT for go/no-go only** (promotion = merge/serve decision; alpha/beta spend) and never quote its verdict as a
   magnitude. Note the budget is the same: SPRT [0,10] at elo1 = +20 reaches its bound in ~1,190 games at 50 % draws
   (`training.glicko.expected_games_to_accept`), i.e. the same ~10 GPU-hours. So the choice between SPRT and fixed-N is
   *decision vs magnitude*, not cost — and only fixed-N produces the CI the question asks for. If promotion must stay
   cheap, scream-test at 16 games with an explicit false-positive budget and promote only on the anchor measurement.

**Prerequisite:** record per-game `(opening_fen, candidate_colour, result, termination)` tuples in the gate record. Today
`Arena.match` logs `openings[games - 1]` (`training/ladder.py:386-387`) — the *consumption index*, not the game index —
so under `parallel = 8` the journal pairs each result with the wrong opening, and paired analysis is impossible to
reconstruct from the record. The item is currently latent (night-v2 runs `sprt_early_stop=False`), but the pipeline
comment at `training/pipeline.py:1306` — "SPRT early stop forces SEQUENTIAL play (match() switches to the sequential path
whenever it is enabled)" — is false: `Arena.run` uses `ThreadPoolExecutor` whenever `parallel > 1` regardless of
`early_stop`, and an early stop at an even *count* of out-of-order completions is **not** colour-balanced (e.g. games
0,2,4,6 finishing first = 4 games, all with the candidate as White), contradicting the docstring at
`training/ladder.py:371-373` ("even, so the two colors stay balanced"). Enabling SPRT with `parallel > 1` would silently
produce a smaller, colour-biased sample and discard the in-flight games. Tag: *CONFIDENT* (code path inspection); the
current configuration does not exercise it.

---

## Verified clean

These are correct as written and I found no defect in them:

- **Colour balance for the fixed-N path.** `Arena.run` forces an even game count (`games + games % 2`,
  `training/ladder.py:321`) and alternates by index (`candidate_is_white = game_index % 2 == 0`, `:326`), so a completed
  fixed-N match is exactly `n/2` games per colour. The historical signature confirms it: the pre-fix 32-game run was
  exactly `16W-0D-16L`, which is what "White won all 32 games" looks like when the candidate holds each colour 16 times.
- **Candidate-perspective scoring.** `training/ladder.py:388-398` now compares the result against the candidate's colour;
  the mirrored-opening cancellation described in `docs/TODO.md:330-344` cannot recur, and the three regression tests
  encode it.
- **Opening pairing and reproducibility.** `sample_gate_openings` mirrors each FEN across a colour pair and derives the
  seed from SHA-256 of `(run_seed, gate_index)` (`training/openings.py:32-42`, `:92-103`); the journal carries all 32 FENs
  for `gate_index 946`, so any gate *is* replayable from `(run_seed, index)`.
- **Wilson formula.** `training/ladder.py:111-120` is the standard Wilson score interval, algebraically correct.
- **SPRT arithmetic.** `sprt_bounds` (`±ln((1-α)/β)` at α=β) and the fixed-draw trinomial LLR
  (`training/sprt.py:73-114`) are correct, and the all-draw ⇒ LLR=0 behaviour is the honest verdict, correctly documented.
  (Its *usefulness* is finding 1; its *math* is fine.)
- **Glicko-2 core.** `training/glicko.py:133-171` matches Glickman's steps 2–6 and is pinned against the paper's worked
  example; `rate_inactive` correctly widens RD and respects the 350 ceiling. The deflation in finding 4 comes from
  applying it to censored results, not from the update rule.
- **Glicko scale separation.** Keeping 1500/350 for Glicko while the run Elo uses base 800 is *documented* and the two
  fields are genuinely additive; the defect is that no consumer says which estimator it is reading (finding 5), not the
  scale choice.
- **Ledger append-only integrity.** 69 rows, 69 unique `(checkpoint, ts)`; no duplicated arena match, so the replay does
  not double-count results. Corrupt lines are skipped, not fatal.
- **The shadowing fix itself.** `7d9710e` renames the gate's local to `combined_score`, and
  `tests/test_pipeline_scoping.py` fails if `run_training` ever rebinds `score`/`load_eval_set`/`decide_promotion` again —
  a good, generic guard for exactly this class of silent metric outage. The remaining eval-set problem (finding 6) is
  about *what* that restored series measures, not about the scoping.

---

### Appendix — numbers derived during this review (reproducible, read-only)

| quantity | value | source |
|---|---|---|
| arena rows / rows with games>0 / all-draw rows | 69 / 64 / **32** | `data/arena.jsonl` |
| rows with ≤4 decisive games | **49 of 64** | `data/arena.jsonl` |
| rate-player RD after 4/5/8/16/32/64 games vs rd=47.5 opponent | 157.5 / 143.8 / 117.5 / 85.5 / 61.4 / 43.8 | `training.glicko.rate_player` |
| `recompute_elos` span over 56 rated checkpoints (base 800, K 32) | **777.1 – 815.7 (38.5)** | replay of `data/arena.jsonl` |
| `metrics.json` `checkpoints` span over 55 entries | **792.0 – 814.5 (22.5)** | `data/metrics.json` |
| replay elo: `ckpt-097632-31284` / `ckpt-093504-29892` / `ckpt-002016-0642` | 811.18 / 815.67 / 777.14 | replay |
| 16-game gate (12 draws, 4 decisive): score sd, 95 % CI | 0.0625, ±0.1225 → ≈ −42 … +135 Elo | derived |
| games to detect +20 Elo at α=0.05, power 0.8 (unpaired) | ≈ 2,366 | derived |
| games for SPRT [0,10] to accept a true +20 Elo | ≈1,190 at 50 % draws (2,373 at 0 % draws); ≈3,550 to accept at elo1 = +10 | `training.glicko.expected_games_to_accept` |
| throughput at parallel 8, 96 sims | 29.6 s/game (64 in 31.6 min) | `data/gate_matches.log` |
