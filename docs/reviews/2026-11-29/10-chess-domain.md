# Chess-domain review — `fix/eval-scorer-name-shadowing`

Scope: chess rules, rule-state encoding, adjudication and stored game results.
Files read: `gambit_core/src/{position,encoder,mcts,selfplay,lib,ort_eval}.rs`,
`training/{encoder,selfplay,evaluator,sf_data,ladder,eval_set,pipeline,rust_workers,model,trainer,tensorize}.py`,
`server/{engine,db,reaper,model_server,ws}.py`, `server/api/{play,analyze}.py`,
`scripts/{gen_sf_labels,export_onnx,warmstart_v2}.py`,
`tests/{test_gambit_core,test_gambit_core_selfplay,test_gate_scoring_colour,test_gen_sf_labels_*}.py`.

Method: read + grep, plus two read-only probes against the installed wheel/python-chess
(`D:\temp\opencode\checks\enc_parity.py`): (a) python-chess `outcome(claim_draw=True)` vs
`outcome()` on a claimable threefold; (b) `gambit_core.encode_batch_v2` vs
`training.encoder.encode_v2` over 480 rows from 3 starts (ep, castling, black-to-move).
No repo file was modified. HEAD was `8dbbe1f` while reviewing; `gambit_core/src/{mcts,selfplay}.rs`
had unrelated concurrent cosmetic edits — line numbers below are re-verified against the worktree.

Counts: **1 high, 2 medium, 3 low** (0 blocker).

---

## HIGH

### H1. A *claimable* draw crashes the move handler and loses the ply it just played
`server/engine.py:151-154` (also `server/engine.py:206`)

```python
151:    if not session.board.is_game_over(claim_draw=True):
152:        return
153:    outcome = session.board.outcome()
154:    assert outcome is not None  # is_game_over() guarantees an outcome
```

`is_game_over(claim_draw=True)` is true for a **claimable** threefold / fifty-move, but
`outcome()` defaults to `claim_draw=False` and returns `None` for exactly those
(`.venv/.../chess/__init__.py:2084-2091`). The assert fires.

Trigger (verified with the pinned python-chess 1.11.2): human plays the knight shuffle
`1.Nf3 Nf6 2.Ng1 Ng8 3.Nf3 Nf6 4.Ng1 Ng8` against any opponent that mirrors it, or a
fifty-move claim (clock 99 + one legal quiet move). Measured:

```
claimable3fold True is_game_over cd True outcome() None
outcome(cd) Outcome(termination=THREEFOLD_REPETITION, winner=None)
```

Consequences: `_push()` has already advanced `board`/`sans`/`ucis`/`fens`, then
`_finish_if_over` raises `AssertionError` (not a `GameError`), so `api/play.py:68-70`
does not convert it and **`_persist()` never runs** — the in-memory game is one ply ahead
of SQLite, and a restart silently rewinds the game. The session also stays `status="active"`,
so the game is never finished. The sibling bug at `engine.py:206` (`_opponent_move_sync`
returns `None` on a claimable board) means when the *engine's* move creates the claim,
`_finish_if_over` is never called at all and the game sits "active" with no reply.

Fix: `outcome = session.board.outcome(claim_draw=True)` (and keep the return value
`None`-checked), and add a server test with the shuffle above. Separately decide the
policy: FIDE makes only the 75-move / fivefold rules automatic, so auto-ending a live game
on a *claimable* threefold should be an explicit product choice, not a side effect of
passing `claim_draw=True` to the probe.

**CONFIDENT** (reproduced; no server test covers repetition — `grep threefold tests/`
only hits the training/FastBoard tests).

---

## MEDIUM

### M1. Warm-start and ONNX probes feed history planes in the wrong order
`scripts/warmstart_v2.py:97`, `scripts/export_onnx.py:54`

```python
54:        out.append(encode_v2(board, history[-7:] if history else None))
```
with `history` built chronologically (`history.append(board.copy())` after each push).
`encode_v2` requires **newest-first** (`history[0] == t-1`, `training/encoder.py:388`).
`history[-7:]` is `[t-7 … t-1]`, so planes 12-23 receive the *oldest* window position and
the deep block 29-100 is reversed; for ply < 7 the start-position padding lands in the
*newest* slots (planes 29-40) instead of the oldest.

Trigger: any probe row, e.g. `1.e4 e5 2.Nf3 Nc6` → `history=[P0,P1,P2,P3]`; measured
`encode_v2(board, history[-7:]) != encode_state_v2(board)` (8 planes differ) and
`encode_v2(board, reversed(history[-7:])) == encode_state_v2(board)` exactly.

Impact: `warmstart_v2` prints its "transfer proven" KL gate using a v1 teacher fed a
corrupted `prev_board` plane, and `export_onnx.py` commits those inputs as
`tests/fixtures/onnx_parity_v2.npz` — the H1/H4 ONNX parity gate therefore never exercises
a correctly ordered history. This is the same class of bug already fixed in
`scripts/gen_sf_labels.py:97-102`; these two scripts were missed.

Fix: `encode_v2(board, list(reversed(history[-7:])) if history else None)` (or call
`v2_history_from_stack`), then regenerate the committed fixture.

**CONFIDENT** (arithmetically verified against `encode_state_v2`).

### M2. The Stockfish-backed data providers still emit 29-plane rows under the 104-plane pipeline
`training/sf_data.py:122` and `training/sf_data.py:229`

```python
122:            pending.append((encode_state(board, prev_board), policy.copy(), board.turn))
229:        pending.append((encode_state(board, prev_board), policy, board.turn, value_override))
```

`self_play_game` honours `config.encoder_version` (`training/selfplay.py:1520-1526`,
set from the model at `training/pipeline.py:846-848`), and `NIGHT_V2_PROFILE.model` is
`in_channels=104` (`pipeline.py:264-271`). `distill_game` / `play_nn_vs_sf` ignore it and
hard-code the v1 encoder.

Trigger: any `--regime sf-distill` / `sf-games` (also `hybrid`'s distill phase) run with the
current champion. Rows are `(29,8,8)`; the first `buffer.add` stacks them next to 104-plane
spool rows (`torch.stack` shape error) or the first forward hits
`Conv2d(29 vs 104)` — the regime is simply unusable on the v2 model, and if a 29-plane
checkpoint is loaded instead the "distillation" rows silently train a different plane layout
than the served model.

Fix: thread `config.encoder_version` into both providers and use
`encode_state_v2(board)` / `encode_v2(board, v2_history_from_stack(board))` for v2, exactly
like `self_play_game`; assert the row count in a provider test.

**CONFIDENT**.

---

## LOW

### L1. `is_terminal()`/`outcome()` promote the fifty-move *claim* to an automatic rule
`gambit_core/src/position.rs:404-412` (doc claim at `:401`, `:408`)

```rust
401:    /// Matches python-chess `is_game_over()` for the history-independent
408:        if self.halfmove_clock >= 100 {
409:            return true; // python-chess is_fifty_moves() (mate already excluded)
```

python-chess's automatic thresholds are 75 moves (clock 150) and fivefold; clock 100 is only
`can_claim_fifty_moves()`. Trigger: `8/8/8/8/8/1k6/8/1K1R4 w - - 100 80` →
`gambit_core.outcome(fen) == "1/2-1/2"`, while `chess.Board(fen).outcome()` is `None`
(`is_game_over()` false). The docstring and `tests/test_gambit_core.py:224-229` cement the
wrong equivalence. Today only the `Board.is_terminal()`/`outcome(fen)` helpers expose it
(the search uses the correct `is_game_over_claim`), so no stored result is affected — but
any future "derive the result from the final FEN" path would record draws that never happened.

Fix: either use 150/fivefold for `is_terminal`/`outcome` (matching `is_game_over()`), or
rename/document them as claim-aware and keep `is_game_over_claim` as the only adjudicator.

**CONFIDENT** (semantics), impact currently latent.

### L2. `MatchResult.openings` is mis-attributed when gate games run in parallel
`training/ladder.py:379-385`

```python
382:        for result, candidate_color, _termination in self.run(...):
383:            games += 1
384:            if openings:
385:                played_openings.append(openings[games - 1])
```

`Arena.run` yields in **completion order** when `parallel > 1` (`as_completed`,
`ladder.py:353-361`), and the production gate is `parallel=8` (`pipeline.py:335-347`).
So `openings[games-1]` is not the opening the just-finished game used; the persisted gate
record no longer proves the mirrored-pair pairing that `sample_gate_openings` guarantees
(`training/openings.py:92-103`). Trigger: any 8-way gate; opening #1 can be logged for a
game that started from opening #17.

Fix: yield `(game_index, result, candidate_color, termination)` and index `openings[game_index]`.

**CONFIDENT**.

### L3. Frozen-eval scorer rounds soft/TB values differently from the training label
`training/eval_set.py:131` vs `training/trainer.py:59-64`

```python
131:                cls = torch.round(1.0 - v_batch).long().clamp(0, 2).to(device)
```
`wdl_targets` uses strict `> 0.5` / `< -0.5`, so a value of exactly `+0.5` trains as **draw**
but `round(1-0.5) = 0` scores as a **win** (and `-0.5` → `round(1.5) = 2` → loss, where
training says draw). `TablebaseCorrector` deliberately emits `±0.5` for cursed
wins/blessed losses (`training/tablebase.py:12-17`), and soft-Z capped-game rows are
continuous too, so the `[EVAL]` series systematically disagrees with the loss for those rows.

Fix: derive the class with the same rule as `wdl_targets` (e.g.
`torch.where(v > 0.5, 0, torch.where(v < -0.5, 2, 1))`).

**CONFIDENT** (metric-only).

---

## Verified clean

Checked and found correct (sampled, plus existing differential gates):

* **Castling rights** — `clean_castling_rights` (king on e1/e8, rook on a1/h1/a8/h8) matches
  python-chess, including the `_stack`-present fast path; rights cleared on king/rook moves
  and on rook capture; the four planes are the side-to-move's perspective, verified for
  black-to-move rows.
* **En passant** — raw ep target stored unconditionally on a double push and dropped on every
  other move (`Position::make`), FEN round-trip uses `en_passant="fen"` semantics, legal-ep
  hiding (`fen_legal_ep`) matches `Board.fen()`; ep plane 28 is rank-mirrored; ep capture
  encodes as a pawn diagonal; ep is in the transposition key only when a fully legal capture
  exists (`TranspositionKey::ep`, and `opponent_turn_key` forcing `ep=None` is correct —
  verified that python-chess reports `has_legal_en_passant()==False` for the flipped side).
* **Promotion** — queen promotions ride the queen-like planes, underpromotions use
  `64 + (df+1)*3 + {N,B,R}` with df computed in perspective coordinates (unchanged by the
  rank flip), so black underpromotions land on the same planes; `decode_index` round-trips.
* **Mate / stalemate / insufficient material** — `has_insufficient_material` is a faithful
  port (K+N and K+B same-square-colour only, KNN-vs-K false, opponent pieces that allow a
  self-mate correctly excluded); `outcome()` orders mate → stalemate → draw.
* **Threefold / fifty-move claims** — Rust `suffix_count` mirrors python-chess's Counter walk
  (count the current position, stop *before* counting the parent of an irreversible move),
  the `>=3` "now" and `>=2` "in one move" branches match, `is_irreversible` includes zeroing,
  castling-rights reduction and the ep-cession term, and `FastBoard`'s replay-free overrides
  reproduce the same keys/root-cleaning.
* **Move-legality of client input** — pydantic restricts `from`/`to`/`promotion`, and every
  promotion path (`engine._apply_human_move`, `Position::make_move_uci`, `find_legal_uci`,
  `_session_from_row` replay, `sf_data`, `gen_sf_labels._coerce_move`) validates against the
  legal move list; castling is only accepted as the king's two-square UCI.
* **73 policy planes / 4672 and 104 input planes** — encoder, `ModelConfig.policy_planes=73`
  (`policy_moves=4672`), ONNX dummy input `(1, in_channels, 8, 8)` and the Rust/ONNX
  `input (N,104,8,8)` agree; `wdl` scalar derivation (W−L) is identical in
  `model.value_head_scalar` and `ort_eval::wdl_scalar_batch`.
* **History plane ordering** — production Rust self-play uses
  `history.positions.iter().rev().take(7)` while Python uses `v2_history_from_stack`
  (newest-first, 7 steps); both feed plane 12-23 = t-1 and 29-100 = t-2…t-7, and
  `gen_sf_labels` now builds newest-first. `encode_history` in `ort_eval` correctly drops the
  leaf before reversing.
* **Colour mirroring** — `flip = side_to_move == Black`, `sq ^ 56` applied consistently to
  from/to/ep/history planes; planes 101-103 are unmirrored globals; policy indices are
  perspective coordinates on encode and decode.
* **Movegen agreement** — `gambit_core.legal_move_pairs` returned the identical order as
  python-chess `board.legal_moves` on 7,199 positions (309 of them in check), so search-side
  (Rust) and server-side (python-chess) move generation cannot disagree on order or content.
* **Encoder parity** — `gambit_core.encode_batch_v2` was bit-identical to
  `training.encoder.encode_v2` (full newest-first history) on 480 rows spanning games with
  castling, an en-passant-capture start and black-to-move states; promotion planes were
  checked against the `policy_index_underpromotions` battery in `encoder.rs` (Q/R/B/N,
  capture and quiet, both colours) rather than by the sampled probe.
