# Performance review — GPU / iteration wall clock
Branch `fix/eval-scorer-name-shadowing` (2fa8b10 + 7d9710e). Read-only review; nothing executed.

## Where the wall clock actually goes (cost model, from the run's own logs)

Measured from `data/rust_workers.err.log` (4 workers, pcr_p_full=0.25, fp-k on, soft-resign on):

| pair | plies | seconds | s/ply |
|---|---|---|---|
| w2 game37→38 | 66 | 110 | 1.67 |
| w0 game35→36? (14:17:08→14:22:15) | 163 | 307 | 1.88 |
| w1 game40→41 | 64 | 150 | 2.34 |
| w3 game37→38 | 96 | 221 | 2.30 |

≈ **1.9–2.0 s per ply**, i.e. ~8 ms per simulation with ~255 sims/ply (8 forced-full plies @600 + 25 % of the rest @600 + 75 % @100).

Compare `data/exp_batch_ab.log` (fleet stopped, one process):

```
    1    0.044       474    1.250   0.557   0.50
    8    0.095      1269    1.740   0.403   0.51
```

b1 = **474 sims/s** solo. Four independent batch-1 workers give 4 × 2.1 ms = ~8.4 ms/sim serialized, i.e. the fleet is **GPU-serialized and adds nothing**: aggregate ≈ one batch-1 process. So:

* iteration = 32 games × ~110 plies × 255 sims ≈ **0.9 M evals** ÷ 474 sims/s ≈ **31 min** — the entire 27 min iteration is self-play.
* drain (≤5 s top-up poll), 96 × 512 train steps (~11 s per the profile's own note), eval-set scoring (419 KB set, <2 s), ONNX export (16.5 MB, ~1–2 s), checkpoint+state: all overlap with fleet play and are **<8 % combined**.
* 98 % utilisation at 162 W is the signature of launch-bound b1 work: ~25–30 kernels of ~1 µs each per eval inside a ~2.1 ms call ⇒ **>90 % of each eval is launch/sync/copy, not maths.**

Consequence: every item below is graded by "does it raise fleet sims/s", because that *is* the iteration.

---

## HIGH-1 — No CUDA graph, no I/O binding: 90 %+ of every eval is launch overhead. CONFIDENT
`gambit_core/src/ort_eval.rs:262` (EP registration), `:217-235` (`forward`), `:324` (`evaluate_history`)

```rust
match CUDA::default().register(&mut builder) {          // ort_eval.rs:262 — all-EP-defaults
let input = Tensor::from_array((vec![...], planes.to_vec()))?;   // :217-220 fresh alloc+copy per call
let policy = outputs[POLICY_NAME].try_extract_tensor::<f32>()?;  // :226-229 host copy per call
```

Cost model: `GambitNet` 10×128 = 4.1 M params ⇒ ~0.4 GFLOP/eval fwd ⇒ ~20–180 µs of real GPU maths per position. Measured 2.1 ms ⇒ **~95 % overhead** (host→device copy, per-node launch, sync). ort 2.0.0-rc.15 already exposes the fix: `CUDA::with_cuda_graph(bool)` (`<ort>/src/ep/cuda.rs:232`) whose doc states the constraint we can meet — "Input/output shapes cannot change across inference calls … `IoBinding` must be used", and `Session::run_binding` exists (`src/session/run.rs:109`).

Fix: export with a **static** batch (`rust_workers.py:639` currently sets `dynamic_axes` on dim 0), add `with_cuda_graph(true) + with_arena_extend_strategy(SameAsRequested)`, create one `IoBinding` at load with persistent input/output tensors, call `run_binding` instead of `run`, and read outputs through the bound tensor. Add `with_tf32(true)` and `with_prefer_nhwc(true)` in the same patch. b1 tree semantics are untouched, so the policy targets cannot change (verify with the existing 1e-5 ONNX parity fixture).

**Expected payoff: 40–65 % of iteration wall clock** (per-eval 2.1 ms → 0.3–0.7 ms ⇒ ~1400–2800 sims/s; extrapolated 27 min → 10–16 min). Cheapest of the big levers and zero quality risk.

## HIGH-2 — The b1-vs-batch verdict is confounded by `virtual_loss = 1.0`; batching is worth 2.7× at *identical* sims. CONFIDENT
`gambit_core/src/mcts.rs:481` (`add_virtual_loss`), `:595-597` (`effective_value_mean` in PUCT), `selfplay.rs:363-374` (cfg keeps `..SearchConfig::default()`)

```rust
tree.add_virtual_loss(child);                    // mcts.rs:481 — every in-wave descent
let exploit = -child.effective_value_mean(cfg.virtual_loss);   // :595
```

Cost model: with `batch_size = 8` each wave injects up to 8 pending visits at **+1.0 value** into `(value_sum + vl*pending)/n` (`tree.rs:99-106`), i.e. a child with 8 pendings reports `value_mean = 1.0` — a full-ply "certain win" for the parent to avoid. That is what flattens the targets (entropy 1.25 → 1.74), not batching per se; KataGo-style implementations use a *fraction* of a visit. `mcts.rs:493-498` already handles two descents hitting one node in the same wave (inline single eval), so a small virtual loss degrades gracefully into wasted batch slots, never into wrong trees.

Fix (an experiment, not a refactor): plumb `virtual_loss` through `SelfPlayParams`/`selfplay_game`/`--virtual-loss`, then re-run `scripts/bench_batch_search.py --batches 1 8` at `virtual_loss ∈ {0.05, 0.2, 0.5}` on the same seeds. Accept b8 only if entropy stays ≈1.25.

**Expected payoff: 45–60 % of iteration wall clock** if b8/vl≈0.2 holds quality (bench: 474 → 1269 sims/s solo ⇒ 27 min → 11–14 min). Mutually exclusive with HIGH-1's sizing — graph + b8 compounds if both land, but measure them separately.

## HIGH-3 — A fresh ORT session (Level-3 rewrite + CUDA-EP init + **exhaustive** cuDNN autotune) per game. CONFIDENT
`gambit_core/src/lib.rs:335` inside `selfplay_game`, called once per game from `scripts/rust_worker.py:198`

```rust
let model = ort_eval::OrtModel::load(std::path::Path::new(model_path), ...)?;   // lib.rs:335
```

Cost model: `CUDA::default()` leaves `cudnn_conv_algo_search` at its documented default `Exhaustive` (`<ort>/src/ep/cuda.rs:56-72`: "The first execution of a graph will be slow while possible convolution algorithms are tested"), plus `GraphOptimizationLevel::Level3` and a fresh CUDA arena — 0.3–2 s per session on this net, and it is GPU work, so it serializes with the fleet. 4 workers × ~8 games/iteration = **32 inits/iteration ⇒ 10–64 s ≈ 1–4 %**, plus 4× arena/workspace churn on a commit-limited box. Nothing needs the reload: `ModelWatcher` already only changes version between games.

Fix: cache the loaded `OrtModel` in a `OnceLock<Mutex<(path, mtime, OrtModel)>>` and reload only when the pointer's file changes; add `with_conv_algorithm_search(Heuristic)` (`cuda.rs:176`). Bonus: the cached session makes HIGH-1's graph capture a once-per-version cost instead of once-per-game.

**Expected payoff: 1–4 % of iteration wall clock** and removes the first-evals-are-slow warm-up at every game boundary.

---

## MEDIUM-4 — Per-leaf game-over claim check is O(legal × history) with a second movegen per leaf. CONFIDENT
`gambit_core/src/mcts.rs:499` + `:370-376` + `:514-515` + `:671`

```rust
} else if is_game_over_claim(&seq, &pos, &pos.legal_moves()) {      // mcts.rs:499
    let next = leaf.make(*m);                                       // :371
    if seq.suffix_count(last, &next_key) >= 2 { return true; }      // :373
```

Cost model: every leaf pays `legal_moves()` twice (here and again in `expand_leaf_with_logits`/`legal_moves_python_order`), plus, for each of ~35 legal moves, `make` + `transposition_key` + a `suffix_count` walk over the reversible suffix (~10–30 plies) ⇒ **~15–25 µs/leaf** ⇒ ~4–6 ms/ply at ~255 sims. Today that is **~0.3 %** of 1.9 s/ply and it is hidden behind the 2 ms GPU wait on the other three workers, so it is *not* current pain. It becomes 10–20 % the moment HIGH-1/HIGH-2 land (per-sim 2.1 ms → 0.1–0.3 ms), and `Seq::full_path()` allocates a whole-history `Vec<Position>` per leaf (`mcts.rs:507`) that is then cloned again at `:515`.

Fix: one movegen per leaf (pass `legal` into `expand`), skip the reachable-threefold loop when the position has no candidate repetition (gate on `clock < 98` and on a cheap Zobrist set of the reversible suffix), and capture only the last 7 positions instead of `full_path()`+clone. Do it *after* the inference work, not before.

**Expected payoff: ~0.3 % now, 10–20 % after HIGH-1/HIGH-2.**

## LOW-5 — Every spool tensor is base64-decoded and scanned twice per game. CONFIDENT
`training/rust_workers.py:218-225` (`validate_game_record`) and `:240-246` (`read_game_record`)

```rust
planes = _b64_decode_f32(ex["board_tensor_b64"], ...)   // :218 inside validate
...
ex["board_tensor"] = _b64_decode_f32(ex.pop("board_tensor_b64"), ...)   // :241 again
```

Cost model: log shows 2.9–11.8 MB of JSON per game; 32 games ≈ 150–250 MB/iteration decoded twice with `np.isfinite` sweeps over 6 656 + 4 672 floats/ply ⇒ **~2–4 s/iteration ≈ 0.2 %**. Also `json.dumps` writes ~6 MB text per game on the worker (per game, noise).

Fix: validate the *decoded* arrays once and return them from `validate_game_record` (or validate shapes/lengths from the b64 length before decode), so `read_game_record` reuses the arrays. Fold the `np.isfinite`/`sum≈1` checks into the single decode pass.

**Expected payoff: ~0.2 % of iteration wall clock**, but it is pure waste and a 2× I/O amplification.

## LOW-6 — Checkpoint state is materialised 3× in RAM (900 MB each) and then fully re-read to "verify". CONFIDENT
`training/resume.py:202-204` and `:304`

```rust
handle = io.BytesIO()
np.savez(handle, planes=planes, policies=policies, values=values)
return handle.getvalue()          // full second copy of the ~900 MB blob
...
torch.load(target, map_location="cpu", weights_only=False)   // :304 full 700 MB re-read + unpickle
```

Cost model: 40 k × (6 656 + 4 672) fp16 = 532 + 374 MB; `getvalue()` duplicates it, `torch.save` + `fsync` writes 700 MB, then `torch.load` reads it back every 4 iterations (`checkpoint_every_iterations=4`) ⇒ peak ~2.5–3 GB commit on a 16 GB / 41.9 GB box (the 2026-11-27 crash cascade was exactly this allocation class) and ~3–6 s wall each save.

Fix: `np.savez` straight to the final path (or `savez` into a sibling `.npz` referenced from the payload) instead of BytesIO+`getvalue()`; verify by checking the torch zip directory + `buffer_npz` length/`planes.shape` header rather than a full `torch.load`.

**Expected payoff: ~1 % of wall clock, mostly removed pagefile risk** (off the critical path while self-play saturates the GPU, on it during a restart).

---

## What I would do first
**HIGH-1** (CUDA graph + IoBinding + static export + tf32). It is ~50 lines confined to `OrtModel::forward`, changes no search semantics so the b1 policy-target decision is preserved bit-for-bit, and it attacks the measured bottleneck directly (95 % of a 2.1 ms call is overhead). Land it, confirm `used_cuda` and the 1e-5 parity fixture, then re-time 8 games/worker. HIGH-2 (virtual-loss re-measure) is the next experiment because it is config + one plumbed float, and the two compound.

## Verified clean (checked, no finding)
* Encoder is computed **once** per played ply and reused for the training example (`selfplay.rs:407-409`) — the search's leaf encoding is not redone for the buffer; no double v2 encoding anywhere in the hot path.
* Tree is a flat arena (`tree.rs:111-158`), `Node.children` only; descent/backup are O(depth) with no per-node heap allocation. `expand` is O(legal moves). No O(n²) in selection or backup.
* `Seq::new` hashes the history once per search (not per sim); the per-leaf `full_path()` copy is the only per-leaf allocation of note (folded into MEDIUM-4).
* Spool claiming is `os.replace` per file, globs *inbox only*, and `processed/` is bounded (20 003 files present, pruned every iteration at ~0.3–1 s — 0.03 %, acceptable).
* Train cost is genuinely small: 96 × 512 = 49 k samples × ~1.2 GFLOP ≈ 60 TFLOP ⇒ ~11 s at 10–20 % MFU, matching the profile comment; the frozen eval set is 419 KB.
* ONNX export: 16.5 MB, atomic temp+rename, `sha256` of 16 MB ≈ 20 ms, 60 kept ≈ 1 GB. Fine.
* `ModelWatcher` stats one pointer file per game; hot-reload happens between games only. Fine.
* `--search-batch 1` is correctly plumbed and defaults to bit-identical sequential search; PCR/soft-resign flags reach the Rust params.
