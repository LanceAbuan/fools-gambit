"""Resumable runs (FS-5) + warm-start resolution (FS-3 hybrid/finetune).

Run state — everything needed to rebuild a run EXACTLY after a kill:
model weights, optimizer state, replay-buffer contents, RNG states (torch,
numpy global, and the run's play generator), the iteration counter, and the
champion provenance. Persisted via `torch.save` under
``runs/<regime>/<run-id>/state/state-<steps>.pt`` at every checkpoint
(`training.pipeline` owns the cadence) and restored by
`load_latest_run_state`.

Warm-start resolution — `RegimeConfig.warmstart_from` accepts:
  - a regime name ("sf-distill")  -> runs/<regime>/champion.json pointer
  - "champion"                    -> the newest champion across all regimes
  - a filesystem path to a .pt    -> loaded directly
  - an HF repo id ("user/repo")   -> downloaded from the Hub (best-effort)
Anything unresolvable logs a warning and returns None: a missing warm start
must degrade to a fresh run, never crash one.

State-file format (audit F-2): the replay buffer persists as an npz blob
(`buffer_npz`) instead of a pickled per-example list. v1 planes are 0/1 and
stay fp16; v2 planes stay fp32 because repetition planes contain 1/3 and 2/3.
Policy targets round at ~1e-3 relative in fp16 (see _BUFFER_FP16). TRN-006 adds
the per-row `policy_masks` vector so PCR value-only rows (mask 0.0) stay masked
across a restart; blobs written before it default every row to 1.0 with a
warning. Legacy state files (pickled `buffer_examples`) still restore, and only
the newest STATE_FILES_TO_KEEP state files are kept on disk.
"""
from __future__ import annotations

import contextlib
import io
import json
import logging
import math
import os
import time
import zipfile
from collections import deque
from collections.abc import Mapping
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Protocol

import numpy as np
import torch

from .durability import fsync_directory
from .regimes import REGIME_NAMES, RunPaths

log = logging.getLogger(__name__)


class ResumeIdentityError(ValueError):
    """A persisted state belongs to an incompatible profile or replay backend.

    Distinct from structural/semantic load failures: these must abort resume
    immediately instead of falling back to an older state with different run
    semantics.
    """


STATE_PREFIX = "state-"
STATE_METADATA_SUFFIX = ".meta.json"


def state_metadata_path(state_path: Path) -> Path:
    """Sidecar beside each state file carrying plain-JSON rating metadata."""
    return state_path.with_name(state_path.name + STATE_METADATA_SUFFIX)
# Audit F-2: the replay buffer dominates state-file size (~26 KB/example as a
# pickled list). Tensors persist as an npz blob: v1 planes are 0/1 (fp16-exact),
# v2 planes stay fp32 because repetition planes contain 1/3 and 2/3, and policy
# targets take ~1e-3 relative rounding in fp16. Flip to False for exact-fp32
# policies too (roughly 2x larger).
_BUFFER_FP16 = True
# Audit F-2: state files previously accumulated unbounded (one full-buffer
# dump per checkpoint); keep only the newest few.
STATE_FILES_TO_KEEP = 2
# Memory bound on the persisted replay buffer: 30k v1 examples is ~0.5 GB;
# v2 planes are fp32 and therefore larger. The in-RAM buffer can be larger;
# persistence only needs a representative window, and a bounded blob cannot
# OOM the trainer under a small pagefile.
MAX_PERSISTED_EXAMPLES = 30_000


@dataclass
class RunState:
    """The restorable slice of one run's progress (FS-5)."""

    iterations_completed: int
    steps: int
    games_played: int
    champion_tag: str | None
    champion_elo: float
    profile_signature: dict[str, object]
    # U9: the champion lineage's Glicko-2 record {r, rd, sigma}; None on
    # state files written before U9 (restore falls back to the ledger
    # replay, then the default prior — never a crash).
    champion_glicko: dict[str, float] | None = None
    # TRN-006: EMA shadow tensors paired with this exact model/optimizer state.
    # None on state files written before EMA pairing (or when EMA is disabled).
    ema_state: dict[str, torch.Tensor] | None = None
    # Lifetime arena games and ladder marker clock. Both were session-local
    # before, so resume under-reported arena totals and re-fired wall-clock
    # ladder markers (extra gates) or postponed them.
    arena_games_total: int = 0
    last_snapshot_minute: float = 0.0
    # Cumulative run minutes across resumes (hybrid distill/ladder clocks).
    elapsed_minutes: float = 0.0
    # Monotonic journal/live-stream game-slot cursor (advances by planned
    # attempts, including failed/skipped parallel games, so slots are never
    # reused within a run).
    journal_slots: int = 0
    # Current-iteration counters persisted on starved rust-spool retries so a
    # resume tops up to the iteration target instead of over-collecting and
    # reports games/hour over the whole iteration.
    iteration_games: int = 0
    iteration_collect_seconds: float = 0.0
    # Explicit marker for the OOM-fallback state written WITHOUT the replay
    # buffer. Restoring one must reset current-iteration counters and reconcile
    # requeued claims instead of double-counting their games/archive rows.
    buffer_omitted: bool = False
    # Claims counted in this state's games_played whose rows were withheld by
    # the buffer-less save (they will be requeued by startup recovery).
    requeued_claims: list[str] | None = None
    # Per-claim distance-from-buffer-end recorded for the committed claims in
    # the state, used to keep failed-ack carry claims accounted for.
    spool_claim_distances: dict[str, int] = field(default_factory=dict)


def profile_signature(profile: object, regime: object | None = None) -> dict[str, object]:
    """Serializable profile snapshot saved with every state (mismatch guard)."""
    from .pipeline import TrainingProfile  # local import avoids a cycle
    from .regimes import RegimeConfig, config_hash, get_regime

    assert isinstance(profile, TrainingProfile)
    effective_regime = regime
    if effective_regime is None:
        effective_regime = get_regime(profile.regime)
    assert isinstance(effective_regime, RegimeConfig)
    return {
        "name": profile.name,
        "regime": profile.regime,
        "model": profile.model.to_dict(),
        "iterations": profile.iterations,
        "games_per_iteration": profile.games_per_iteration,
        "max_plies": profile.max_plies,
        "temperature_plies": profile.temperature_plies,
        "censored_value_policy": profile.censored_value_policy,
        "sims": profile.sims,
        "train_steps": profile.train_steps,
        "batch_size": profile.batch_size,
        "min_examples": profile.min_examples,
        "buffer_size": profile.buffer_size,
        "parallel_games": profile.parallel_games,
        "stream_games": profile.stream_games,
        "use_fastpath": profile.use_fastpath,
        "snapshot_every_iteration": profile.snapshot_every_iteration,
        "checkpoint_every_iterations": profile.checkpoint_every_iterations,
        "gate_every_iterations": profile.gate_every_iterations,
        # Measurement / search settings (additive non-strict keys: old state
        # files without them still resume; a mid-run change warns).
        "search_backend": profile.search_backend,
        "selfplay_backend": profile.selfplay_backend,
        "eval_every": profile.eval_every,
        "eval_set_path": profile.eval_set_path,
        # Optimization dynamics: changing these mid-run must at least warn
        # (resume used to silently load optimizer state into a different
        # optimizer class or change clipping/EMA behavior).
        "optimizer_kind": profile.optimizer_kind,
        "weight_decay": profile.weight_decay,
        "grad_clip": profile.grad_clip,
        "ema_decay": profile.ema_decay,
        "ema_min_iteration": profile.ema_min_iteration,
        "seed": profile.seed,
        "spool_timeout_s": profile.spool_timeout_s,
        "spool_dir": profile.spool_dir,
        "tb_path": profile.tb_path,
        "lr_warmup_steps": profile.lr_warmup_steps,
        "lr_cosine": profile.lr_cosine,
        "lr_floor_ratio": profile.lr_floor_ratio,
        "base_lr": profile.base_lr,
        "archive_games": profile.archive_games,
        "archive_selfplay": profile.archive_selfplay,
        "archive_decisive_only": profile.archive_decisive_only,
        "archive_db_path": profile.archive_db_path,
        # Effective regime identity (learning rate, data source, SF ladder,
        # warmstart minutes, search knobs, ...). Changing regime constants
        # must refuse/flag a resume; the hash covers every RegimeConfig field.
        "regime_config_hash": config_hash(effective_regime),
        # Effective search/playout regime knobs (including CLI overrides);
        # resume must not silently change tree-search semantics.
        "search_kind": effective_regime.search_kind,
        "gumbel_candidates": effective_regime.gumbel_candidates,
        "playout_randomization": effective_regime.playout_randomization,
        "playout_cap_full_prob": effective_regime.playout_cap_full_prob,
        "playout_cap_fast_fraction": effective_regime.playout_cap_fast_fraction,
        "playout_cap_start_ply": effective_regime.playout_cap_start_ply,
        # WP-A: the LR schedule rides in the signature as a NON-strict key —
        # a changed schedule warns (it changes optimization dynamics) but old
        # state files without the key resume silently (additive key).
        "lr_schedule": profile.lr_schedule.to_dict() if profile.lr_schedule is not None else None,
        "ladder": {
            "markers_minutes": list(profile.ladder.markers_minutes),
            "repeat_every_minutes": profile.ladder.repeat_every_minutes,
            "promote_win_rate": profile.ladder.promote_win_rate,
            "arena_games": profile.ladder.arena.games,
            "min_games": profile.ladder.min_games,
            "min_decisive_games": profile.ladder.min_decisive_games,
            "screen_games": profile.ladder.screen_games,
            "screen_threshold": profile.ladder.screen_threshold,
            "confirm_games": profile.ladder.confirm_games,
            "confirm_lower_bound": profile.ladder.confirm_lower_bound,
            "base_elo": profile.ladder.base_elo,
            "k_factor": profile.ladder.k_factor,
            "sprt_elo0": profile.ladder.sprt_elo0,
            "sprt_elo1": profile.ladder.sprt_elo1,
            "sprt_alpha": profile.ladder.sprt_alpha,
            "sprt_beta": profile.ladder.sprt_beta,
            "promote_rd_cap": profile.ladder.promote_rd_cap,
            "arena_num_simulations": profile.ladder.arena.num_simulations,
            "arena_max_plies": profile.ladder.arena.max_plies,
            "arena_parallel": profile.ladder.arena.parallel,
            "arena_search_backend": profile.ladder.arena.search_backend,
            "arena_sprt_early_stop": profile.ladder.arena.sprt_early_stop,
        },
    }


def _model_config_compatible(saved: dict[str, object], current: dict[str, object]) -> bool:
    """True when `current`'s model config is resume-compatible with `saved`.

    Additive-key tolerance (WP-C): a saved pre-WP-C signature's model dict
    lacks `value_head` — its default ("scalar") IS the architecture the state
    was trained with, so a key missing from the SAVED dict is not a change.
    A key present in both dicts with different values still refuses (e.g.
    flipping a run's lineage from scalar to wdl mid-flight).
    """
    for key, value in current.items():
        if key in saved:
            if saved[key] != value:
                return False
        elif key == "value_head" and value != "scalar":
            # A pre-WP-C saved signature with no value_head was scalar; it is
            # not compatible with a WDL head (different output shape).
            return False
    return True


def validate_profile_signature(
    saved: dict[str, object], current: dict[str, object]
) -> None:
    """Refuse to resume a run whose identity-critical knobs changed.

    ``games_per_iteration`` is deliberately NON-strict: it is data volume per
    iteration, not run identity, and tuning it mid-flight (e.g. draining a
    faster worker fleet) must not require a cold start. A change warns.
    """
    strict_keys = ("regime", "model", "batch_size")
    # Search/playout semantics: strict when the saved signature recorded them;
    # pre-round-3 states without the keys stay resumable but warn if the run
    # would move off the legacy defaults.
    strict_if_present_keys = (
        "regime_config_hash",
        "search_kind",
        "gumbel_candidates",
        "playout_randomization",
        "playout_cap_full_prob",
        "playout_cap_fast_fraction",
        "playout_cap_start_ply",
    )
    for key in strict_keys:
        saved_value, current_value = saved.get(key), current.get(key)
        # The model config compares additively (WP-C): keys the saved dict
        # predates (value_head) are not changes; divergent shared keys are.
        if (
            key == "model"
            and isinstance(saved_value, dict)
            and isinstance(current_value, dict)
            and _model_config_compatible(saved_value, current_value)
        ):
            continue
        if saved_value != current_value:
            raise ResumeIdentityError(
                f"cannot resume run: profile '{key}' changed "
                f"({saved_value!r} -> {current_value!r})"
            )
    for key in strict_if_present_keys:
        if key not in saved:
            continue
        if saved.get(key) != current.get(key):
            raise ResumeIdentityError(
                f"cannot resume run: profile '{key}' changed "
                f"({saved.get(key)!r} -> {current.get(key)!r})"
            )
    excluded = set(strict_keys) | set(strict_if_present_keys)
    # Documented defaults for additive signature fields. Older state files
    # predate these keys: a missing saved key means the old value was the
    # documented default, so only a non-default current value is drift (and
    # must warn, never silently resume). Comparing the UNION also catches
    # newly added non-default keys (tb_path/archive_games/optimizer_kind/
    # gate_every_iterations) in either direction.
    documented_defaults: dict[str, object] = {
        "games_per_iteration": 2,
        "max_plies": 8,
        "temperature_plies": 30,
        "censored_value_policy": "root",
        "sims": 2,
        "train_steps": 2,
        "min_examples": 4,
        "buffer_size": 40_000,
        "parallel_games": None,
        "stream_games": None,
        "snapshot_every_iteration": False,
        "checkpoint_every_iterations": 0,
        "use_fastpath": False,
        "search_backend": "python",
        "selfplay_backend": "python",
        "eval_every": 0,
        "eval_set_path": None,
        "optimizer_kind": "adam",
        "weight_decay": 0.0,
        "grad_clip": 0.0,
        "ema_decay": 0.0,
        "ema_min_iteration": 2000,
        "seed": 0,
        "spool_timeout_s": 600.0,
        "spool_dir": None,
        "tb_path": None,
        "lr_warmup_steps": 0,
        "lr_cosine": False,
        "lr_floor_ratio": 0.01,
        "base_lr": None,
        "archive_games": False,
        "archive_selfplay": True,
        "archive_decisive_only": True,
        "archive_db_path": None,
        "gate_every_iterations": 0,
        "search_kind": "puct",
        "gumbel_candidates": 16,
        "playout_randomization": False,
        "playout_cap_full_prob": 0.25,
        "playout_cap_fast_fraction": 0.25,
        "playout_cap_start_ply": 10,
        "lr_schedule": None,
    }
    drifted: list[str] = []
    for key in sorted(set(saved) | set(current)):
        if key in excluded:
            # Strict/present-strict keys were checked above. Legacy state files
            # still warn when a missing strict-if-present key resumes onto
            # non-default semantics (e.g. search_kind -> gumbel).
            if (
                key not in saved
                and key in documented_defaults
                and current.get(key) != documented_defaults[key]
            ):
                drifted.append(key)
            continue
        if key in saved and key in current:
            if saved.get(key) != current.get(key):
                drifted.append(key)
        elif key in saved or (
            key in documented_defaults and current.get(key) != documented_defaults[key]
        ):
            drifted.append(key)
    if drifted:
        log.warning("[RESUME] profile drift on non-strict keys: %s", ", ".join(sorted(drifted)))


class ReplayBufferLike(Protocol):
    """Structural slice of the legacy ``TrainingBuffer`` that FS-5 persists.

    Declared here so resume never imports the legacy trainer module (and its
    heavyweight module side effects) just to read the replay deque.
    """

    buffer: deque[dict[str, Any]]

    def add(self, examples: object) -> None:
        """Append examples (a list or generator) to the replay deque."""
        ...  # pragma: no cover


def _buffer_npz_bytes(examples: list[dict[str, Any]]) -> bytes:
    """Encode replay examples as an in-memory npz (planes, policies, values, masks).

    Built row-by-row into preallocated arrays: the old np.stack of 100k
    float32 planes materialised a 2.6 GB temporary and, with the fleet running
    under a small Windows pagefile, raised `_ArrayMemoryError: unable to
    allocate 2.48 GiB` - which killed the trainer every few iterations
    (2026-11-27 crash loop). Persisting the newest MAX_PERSISTED_EXAMPLES keeps
    the blob bounded regardless of the in-RAM buffer size. v1 planes use fp16;
    v2 planes use fp32 so repetition fractions stay exact.

    TRN-006: `policy_masks` rides in the same npz as an fp32 vector (0.0 on PCR
    value-only rows, 1.0 elsewhere). It is stored separately from the policy
    tensors so a mask is never lost to quantisation; rows without the key
    (legacy callers) persist as 1.0.
    """
    dtype = np.float16 if _BUFFER_FP16 else np.float32
    if len(examples) > MAX_PERSISTED_EXAMPLES:
        log.warning(
            "[RESUME] persisting the newest %d of %d replay examples (memory bound)",
            MAX_PERSISTED_EXAMPLES,
            len(examples),
        )
        examples = examples[-MAX_PERSISTED_EXAMPLES:]
    count = len(examples)
    if count:
        first_planes = np.asarray(examples[0]["board_tensor"])
        # v2 repetition planes contain 1/3 and 2/3, which are not fp16-exact.
        # Keep v2 planes in fp32 so resume reproduces the original tensors;
        # v1 planes are binary and stay fp16 to bound state size.
        planes_dtype = np.float32 if first_planes.shape[0] == 104 else dtype
        planes = np.empty((count, *first_planes.shape), dtype=planes_dtype)
        policies = np.empty((count, np.asarray(examples[0]["policy"]).shape[0]), dtype=dtype)
        for index, ex in enumerate(examples):
            planes[index] = ex["board_tensor"]  # per-row cast, no giant temp
            policies[index] = ex["policy"]
        values = np.fromiter(
            (float(ex["value"]) for ex in examples), dtype=np.float32, count=count
        )
        policy_masks = np.fromiter(
            (float(ex.get("policy_mask", 1.0)) for ex in examples),
            dtype=np.float32,
            count=count,
        )
    else:
        planes = np.zeros((0, 0, 0, 0), dtype=dtype)
        policies = np.zeros((0, 0), dtype=dtype)
        values = np.zeros((0,), dtype=np.float32)
        policy_masks = np.zeros((0,), dtype=np.float32)
    handle = io.BytesIO()
    np.savez(handle, planes=planes, policies=policies, values=values, policy_masks=policy_masks)
    return handle.getvalue()


def _examples_from_npz(data: bytes) -> list[dict[str, Any]]:
    """Decode an npz blob back into replay-example dicts (fp16 -> fp32).

    TRN-006: each row carries its persisted `policy_mask`. A blob written
    before the mask was persisted has no `policy_masks` array; those rows
    default to 1.0 (train policy) with a warning, which is the pre-TRN-006
    behaviour made explicit instead of silent.
    """
    with np.load(io.BytesIO(data)) as npz:
        planes = npz["planes"].astype(np.float32)
        policies = npz["policies"].astype(np.float32)
        values = npz["values"].astype(np.float32)
        stored_masks = (
            npz["policy_masks"].astype(np.float32).reshape(-1)
            if "policy_masks" in npz.files
            else None
        )
    count = values.shape[0]
    if stored_masks is None:
        log.warning(
            "[RESUME] legacy replay blob has no policy_masks; defaulting all "
            "%d rows to policy_mask=1.0 (pre-TRN-006 state file)",
            count,
        )
        policy_masks = np.ones((count,), dtype=np.float32)
    elif stored_masks.shape[0] != count:
        log.warning(
            "[RESUME] replay blob policy_masks has %d rows for %d examples; "
            "defaulting all rows to policy_mask=1.0",
            stored_masks.shape[0],
            count,
        )
        policy_masks = np.ones((count,), dtype=np.float32)
    else:
        policy_masks = stored_masks
    return [
        {
            "board_tensor": planes[i],
            "policy": policies[i],
            "value": float(values[i]),
            "policy_mask": float(policy_masks[i]),
        }
        for i in range(count)
    ]


def _next_state_target(
    paths: RunPaths, steps: int, buffer_omitted: bool
) -> Path:
    """Choose a unique state filename for this save.

    Normal saves at a new step keep the historical ``state-000123.pt`` name.
    Repeated saves at the same step (starved rust-spool retries) get a
    zero-padded sequence suffix so they never overwrite the previous good
    state. Buffer-less OOM-fallback saves always carry ``-nobuf`` so pruning
    and restore can preserve/prefer the last buffered state.
    """
    base = paths.state / f"{STATE_PREFIX}{steps:06d}.pt"
    prefix = f"{STATE_PREFIX}{steps:06d}_"
    existing = list(paths.state.glob(f"{prefix}*.pt")) if paths.state.is_dir() else []
    if not buffer_omitted and not base.exists() and not existing:
        return base
    used_sequences = 0
    for path in existing:
        head = path.stem[len(prefix):].split("-", 1)[0]
        if head.isdigit():
            used_sequences = max(used_sequences, int(head))
    sequence = used_sequences + 1
    while True:
        suffix = f"{sequence:06d}-nobuf" if buffer_omitted else f"{sequence:06d}"
        candidate = paths.state / f"{prefix}{suffix}.pt"
        if not candidate.exists():
            return candidate
        sequence += 1


def _prune_state_files(paths: RunPaths, keep: int = STATE_FILES_TO_KEEP) -> list[Path]:
    """Delete all but the newest `keep` state files (zero-padded = chronological).

    The newest buffered (non ``-nobuf``) state is additionally preserved so a
    run of buffer-less OOM-fallback saves cannot prune the last good resume
    point.
    """
    states = sorted(paths.state.glob(f"{STATE_PREFIX}*.pt"))
    if len(states) <= keep:
        return []
    keep_set = set(states[-keep:])
    buffered = [path for path in states if "-nobuf" not in path.name]
    if buffered:
        keep_set.add(buffered[-1])
    stale = [path for path in states if path not in keep_set]
    for path in stale:
        path.unlink(missing_ok=True)
        state_metadata_path(path).unlink(missing_ok=True)
    if stale:
        log.info("[RESUME] pruned %d old state file(s); keeping newest %d", len(stale), keep)
    return stale


def save_run_state(
    paths: RunPaths,
    *,
    iterations_completed: int,
    model: torch.nn.Module,
    optimizer: torch.optim.Optimizer,
    buffer: ReplayBufferLike,
    play_rng: np.random.Generator,
    steps: int,
    games_played: int,
    champion_tag: str | None,
    champion_elo: float,
    profile: object,
    champion_glicko: dict[str, float] | None = None,
    ema_state: dict[str, torch.Tensor] | None = None,
    spool_claims: list[str] | tuple[str, ...] | None = None,
    replay_rng_state: object | None = None,
    replay_backend: str = "legacy",
    arena_games_total: int = 0,
    last_snapshot_minute: float = 0.0,
    elapsed_minutes: float = 0.0,
    journal_slots: int = 0,
    regime: object | None = None,
    buffer_omitted_out: list[bool] | None = None,
    spool_claim_example_counts: Mapping[str, int] | None = None,
    spool_claim_distances_from_end: Mapping[str, int] | None = None,
    committed_claims_out: list[list[str]] | None = None,
    iteration_games: int = 0,
    iteration_collect_seconds: float = 0.0,
) -> Path:
    """Persist everything needed to rebuild the run exactly (FS-5).

    Buffer tensors go in as an npz blob (v1 planes fp16, v2 planes fp32; see
    _BUFFER_FP16): the pickled per-example list this replaced cost ~26 KB/example
    and made night-profile state files multi-GB. The blob also carries the
    per-row policy mask
    (TRN-006), so PCR value-only rows stay masked after a restart. `ema_state`
    (TRN-006) pairs the EMA shadow with this exact model/optimizer generation;
    it is None when EMA is disabled or the state predates pairing. Older state
    files are pruned to the newest STATE_FILES_TO_KEEP. `champion_glicko` (U9)
    is additive: state files from before it existed simply lack the key, and
    restore reads it with a default so a crash-restart across the upgrade
    stays resume-exact.
    """
    examples = list(buffer.buffer)
    buffer_omitted = False
    try:
        buffer_blob = _buffer_npz_bytes(examples)
    except (MemoryError, ValueError, OSError):
        # Last line of defence: a state WITHOUT the replay buffer still resumes
        # the lineage exactly (weights, optimizer, counters, RNG); the buffer
        # refills from the spool within an hour. Never lose 900 iterations over
        # a failed blob allocation. NOTE: numpy's npz writer raises MemoryError
        # inside write() and then ValueError ("I/O operation on closed file")
        # from close() *while handling it*, so catching MemoryError alone let
        # the process die mid-save (2026-11-27 crash cascade).
        log.exception(
            "[RESUME] could not encode %d replay examples; "
            "saving the state WITHOUT the buffer",
            len(examples),
        )
        buffer_blob = b""
        buffer_omitted = True
    champion_elo_value = float(champion_elo)
    if not math.isfinite(champion_elo_value):
        raise ValueError(f"refusing to save non-finite champion_elo {champion_elo!r}")
    raw_claims = list(spool_claims or ())
    persisted_claim_names: list[str] = []
    persisted_claim_distances: dict[str, int] = {}
    if not buffer_omitted and raw_claims:
        if spool_claim_distances_from_end is not None:
            missing_distances = [
                claim for claim in raw_claims if claim not in spool_claim_distances_from_end
            ]
            if missing_distances:
                raise ValueError(
                    "missing buffer distance for spool claim(s): "
                    + ", ".join(repr(name) for name in missing_distances[:5])
                )
            persisted_count = min(len(examples), MAX_PERSISTED_EXAMPLES)
            for claim in raw_claims:
                distance = int(spool_claim_distances_from_end[claim])
                if distance < 0:
                    raise ValueError(
                        f"spool claim {claim!r} has negative buffer distance {distance}"
                    )
                if distance <= persisted_count:
                    persisted_claim_names.append(claim)
                    persisted_claim_distances[claim] = distance
        elif spool_claim_example_counts is None:
            persisted_claim_names = raw_claims
        else:
            missing_counts = [
                claim for claim in raw_claims if claim not in spool_claim_example_counts
            ]
            if missing_counts:
                raise ValueError(
                    "missing example count for spool claim(s): "
                    + ", ".join(repr(name) for name in missing_counts[:5])
                )
            # The npz keeps only the newest MAX_PERSISTED_EXAMPLES rows. Walk
            # pending claims newest-first and commit only claims whose rows
            # are wholly inside that persisted window; older claims stay in
            # claimed/ for recovery instead of being acknowledged as ingested.
            budget = min(len(examples), MAX_PERSISTED_EXAMPLES)
            committed_reversed: list[str] = []
            for claim in reversed(raw_claims):
                count = int(spool_claim_example_counts[claim])
                if count <= 0:
                    raise ValueError(
                        f"spool claim {claim!r} has non-positive example count {count}"
                    )
                if count > budget:
                    break
                budget -= count
                committed_reversed.append(claim)
            persisted_claim_names = list(reversed(committed_reversed))
    payload = {
        "iterations_completed": iterations_completed,
        "steps": steps,
        "games_played": games_played,
        "model_state": model.state_dict(),
        "optimizer_state": optimizer.state_dict(),
        "buffer_npz": buffer_blob,
        "buffer_count": len(examples),
        "buffer_max_size": buffer.buffer.maxlen,
        "torch_rng_state": torch.get_rng_state(),
        "numpy_rng_state": np.random.get_state(),
        "play_rng_state": play_rng.bit_generator.state,
        # Phase F: the engine replay backend's sampling stream. None for
        # legacy runs; old state files lack the key and restore as before.
        "replay_rng_state": replay_rng_state,
        "champion_tag": champion_tag,
        "champion_elo": champion_elo_value,
        "champion_glicko": champion_glicko,
        "ema_state": ema_state,
        # TRN-005: claims whose games are in this state's replay buffer. On
        # resume, claimed/ files named here are committed to processed/;
        # all other claims are re-queued. If the buffer blob was omitted, or
        # a claim's rows fell outside the persisted window, no claim is
        # committed so those files requeue instead of vanishing.
        "spool_claims": persisted_claim_names,
        "spool_claim_distances": persisted_claim_distances,
        # Explicit buffer-omission marker + the claim names whose games were
        # already counted in games_played but left uncommitted/requeued.
        "buffer_omitted": bool(buffer_omitted),
        "spool_claims_requeued": list(raw_claims) if buffer_omitted else [],
        "profile_signature": profile_signature(profile, regime),
        # Which replay stream replay_rng_state belongs to. Resume refuses
        # to silently drop an engine stream by restoring into the legacy
        # backend (or vice versa).
        "replay_backend": replay_backend,
        "arena_games_total": int(arena_games_total),
        "last_snapshot_minute": float(last_snapshot_minute),
        "elapsed_minutes": float(elapsed_minutes),
        "journal_slots": int(journal_slots),
        # Current-iteration progress (persisted during starved rust retries).
        "iteration_games": int(iteration_games),
        "iteration_collect_seconds": float(iteration_collect_seconds),
        "regime": paths.regime,
        "run_id": paths.run_id,
        "ts": time.time(),
    }
    target = _next_state_target(paths, steps, buffer_omitted)
    # Atomic save: write a sibling temp file, flush+fsync, verify the container,
    # then rename. A crash or a torn write during torch.save previously left a
    # half-written state at the FINAL path, and _prune_state_files then deleted
    # the last good one - i.e. a single bad save could destroy the only resume
    # point. Verification is a zip CRC/structure check, not a full torch.load:
    # materialising a multi-GB state just to validate it is what caused the
    # memory-pressure failures this path must survive.
    tmp = target.with_suffix(target.suffix + ".tmp")
    try:
        with open(tmp, "wb") as fh:
            torch.save(payload, fh)
            fh.flush()
            os.fsync(fh.fileno())
        with zipfile.ZipFile(tmp) as archive:
            bad_member = archive.testzip()
        if bad_member is not None:
            raise OSError(f"corrupt state member {bad_member!r}")
        os.replace(tmp, target)
        fsync_directory(target.parent)
    except BaseException:
        # Never unlink the previous valid state. The temp sibling is the only
        # artifact this failed save owns.
        with contextlib.suppress(OSError):
            tmp.unlink()
        raise
    # Plain-JSON sidecar so rating recovery (scripts/restore_champion.py) can
    # read champion provenance without unpickling numpy RNG objects in the
    # state file under weights_only=True. Best-effort: older/newer readers
    # fall back to restricted pickle metadata extraction.
    meta_path = state_metadata_path(target)
    meta_tmp = meta_path.with_name(meta_path.name + ".tmp")
    try:
        with open(meta_tmp, "w", encoding="utf-8") as meta_fh:
            json.dump(
                {
                    "champion_tag": champion_tag,
                    "champion_elo": champion_elo_value,
                    "champion_glicko": champion_glicko,
                    "iterations_completed": int(iterations_completed),
                    "steps": int(steps),
                    "games_played": int(games_played),
                    "arena_games_total": int(arena_games_total),
                    "ts": time.time(),
                },
                meta_fh,
                allow_nan=False,
            )
            meta_fh.flush()
            os.fsync(meta_fh.fileno())
        os.replace(meta_tmp, meta_path)
    except (OSError, ValueError, TypeError) as exc:
        log.warning("[RESUME] state metadata sidecar failed for %s: %s", target, exc)
        with contextlib.suppress(OSError):
            meta_tmp.unlink()
    # Prune only after the new state is durable and structurally valid. Keep
    # two, so even a semantic load failure leaves the previous resume point.
    _prune_state_files(paths)
    if buffer_omitted_out is not None:
        buffer_omitted_out.append(buffer_omitted)
    if committed_claims_out is not None:
        committed_claims_out.append(list(persisted_claim_names))
    log.info(
        "[RESUME] state saved: %s (iter %d, steps %d, buffer %d%s)",
        target,
        iterations_completed,
        steps,
        len(examples),
        " [buffer omitted]" if buffer_omitted else "",
    )
    return target


def _load_state_file(path: Path) -> dict[str, object] | None:
    """Load one state file with one transient retry; None when unreadable."""
    for attempt in (1, 2):
        try:
            state = torch.load(path, map_location="cpu", weights_only=False)
        except Exception as exc:  # noqa: BLE001 - retry then fall back
            log.error(
                "[RESUME] state file %s unreadable (attempt %d/2): %s",
                path.name,
                attempt,
                exc,
            )
            if attempt == 2:
                return None
            time.sleep(2.0)
            continue
        if isinstance(state, dict):
            log.info("[RESUME] loaded state %s", path)
            return state
        log.error("[RESUME] state file %s is not a dict; trying an older state", path.name)
        return None
    return None


def iter_run_state_candidates(paths: RunPaths):
    """Yield readable (path, state) pairs newest-first, one at a time.

    Transient load failures are retried and then the next-newest file is tried.
    Yielding lazily keeps only one multi-GB state dict resident while the
    caller tries semantic restore and can fall back to an older candidate.
    A buffer-less state (OOM fallback) is deferred behind older states that
    still carry a replay buffer, so it never shadows the last good state; it
    is still yielded if no buffered candidate is usable.
    Raises RuntimeError only when state files exist but none load at all.
    """
    candidates = sorted(paths.state.glob(f"{STATE_PREFIX}*.pt"))
    if not candidates:
        return
    any_loaded = False
    deferred_bufferless: list[tuple[Path, dict[str, object]]] = []
    for latest in reversed(candidates):
        state = _load_state_file(latest)
        if state is None:
            continue
        any_loaded = True
        has_buffer = bool(state.get("buffer_npz")) or bool(state.get("buffer_examples"))
        if not has_buffer:
            log.warning(
                "[RESUME] deferring buffer-less state %s in favor of an older state "
                "with a replay buffer",
                latest.name,
            )
            # Retain the already-loaded state: reloading it in a second pass
            # could fail transiently and the generator would end silently
            # (any_loaded=True -> no RuntimeError), making resume restart at 0.
            deferred_bufferless.append((latest, state))
            state = None
            continue
        yield latest, state
        state = None
    for latest, state in deferred_bufferless:
        yield latest, state
        state = None
    if not any_loaded:
        log.error(
            "[RESUME] NO readable state under %s (%d candidate files) - refusing to start "
            "from scratch; move the unreadable files aside and re-run resume",
            paths.state,
            len(candidates),
        )
        raise RuntimeError(
            f"no readable resume state for run {paths.run_id!r} despite {len(candidates)} "
            "state file(s); refusing to silently restart the lineage"
        )


def load_latest_run_state(paths: RunPaths) -> dict[str, object] | None:
    """Newest READABLE persisted state; None only when no state file exists.

    Transient load failures are retried and then FALL BACK TO THE NEXT-NEWEST
    state file. A 2 GB state can fail to load under memory pressure (that is
    exactly what happened on 2026-11-27: an OpenBLAS allocation error made the
    newest state unreadable, the caller treated None as "new run" and silently
    restarted the lineage at iteration 0). Falling back one step loses two
    iterations; starting over loses nine hundred.
    """
    for _path, state in iter_run_state_candidates(paths):
        return state
    return None


def restore_run_state(
    state: dict[str, object],
    *,
    model: torch.nn.Module,
    optimizer: torch.optim.Optimizer,
    buffer: ReplayBufferLike,
    play_rng: np.random.Generator,
) -> RunState:
    """Rebuild model/optimizer/buffer/RNGs in place; returns the progress counters."""
    model.load_state_dict(state["model_state"])  # type: ignore[arg-type]
    optimizer.load_state_dict(state["optimizer_state"])  # type: ignore[arg-type]
    if state.get("buffer_npz"):
        examples = _examples_from_npz(bytes(state["buffer_npz"]))
    else:  # empty blob = saved without the buffer (OOM fallback) or legacy pickled list
        examples = state.get("buffer_examples", [])
        if not examples:
            log.warning("[RESUME] state carries no replay examples; the buffer will refill from the spool")
    buffer.add(examples)
    replay_rng_state = state.get("replay_rng_state")
    if replay_rng_state is not None:
        set_rng_state = getattr(buffer, "set_rng_state", None)
        if callable(set_rng_state):
            set_rng_state(replay_rng_state)
    torch.set_rng_state(state["torch_rng_state"])  # type: ignore[arg-type]
    np.random.set_state(state["numpy_rng_state"])  # type: ignore[call-overload]
    play_rng.bit_generator.state = state["play_rng_state"]  # type: ignore[assignment]
    restored_elo = float(state.get("champion_elo", 800.0))  # type: ignore[arg-type]
    if not math.isfinite(restored_elo):
        raise ValueError(f"run state has non-finite champion_elo {restored_elo!r}")
    has_buffer = bool(state.get("buffer_npz")) or bool(state.get("buffer_examples"))
    if "buffer_omitted" in state:
        buffer_omitted = bool(state.get("buffer_omitted"))
    else:
        # Legacy buffer-less states (pre-flag OOM fallbacks) carry no blob.
        buffer_omitted = not has_buffer
    raw_requeued = state.get("spool_claims_requeued")
    requeued_claims = (
        [str(name) for name in raw_requeued]
        if isinstance(raw_requeued, (list, tuple))
        else None
    )
    raw_distances = state.get("spool_claim_distances")
    spool_claim_distances: dict[str, int] = {}
    if isinstance(raw_distances, dict):
        for key, value in raw_distances.items():
            if isinstance(value, bool) or not isinstance(value, (int, float)):
                continue
            distance = int(value)
            if distance >= 0:
                spool_claim_distances[str(key)] = distance
    run_state = RunState(
        iterations_completed=int(state["iterations_completed"]),  # type: ignore[arg-type]
        steps=int(state["steps"]),  # type: ignore[arg-type]
        games_played=int(state["games_played"]),  # type: ignore[arg-type]
        champion_tag=state.get("champion_tag"),  # type: ignore[arg-type]
        champion_elo=restored_elo,
        profile_signature=dict(state.get("profile_signature", {})),  # type: ignore[arg-type]
        champion_glicko=state.get("champion_glicko") if isinstance(state.get("champion_glicko"), dict) else None,
        ema_state=state.get("ema_state") if isinstance(state.get("ema_state"), dict) else None,
        arena_games_total=int(state.get("arena_games_total", 0) or 0),
        last_snapshot_minute=float(state.get("last_snapshot_minute", 0.0) or 0.0),
        elapsed_minutes=float(state.get("elapsed_minutes", 0.0) or 0.0),
        journal_slots=int(state.get("journal_slots", 0) or 0),
        iteration_games=0 if buffer_omitted else int(state.get("iteration_games", 0) or 0),
        iteration_collect_seconds=(
            0.0 if buffer_omitted else float(state.get("iteration_collect_seconds", 0.0) or 0.0)
        ),
        buffer_omitted=buffer_omitted,
        requeued_claims=requeued_claims,
        spool_claim_distances=spool_claim_distances,
    )
    log.info(
        "[RESUME] restored: iterations=%d steps=%d games=%d buffer=%d champion=%s",
        run_state.iterations_completed,
        run_state.steps,
        run_state.games_played,
        len(examples),
        run_state.champion_tag,
    )
    return run_state


# ---------------------------------------------------------------------------
# Warm-start resolution (FS-3 hybrid/finetune)
# ---------------------------------------------------------------------------


def _champion_pointer(base_dir: Path, regime: str) -> Path | None:
    pointer = base_dir / regime / "champion.json"
    return pointer if pointer.is_file() else None


def _newest_champion_pointer(base_dir: Path) -> Path | None:
    """The most recently updated champion.json across every regime."""
    best: tuple[float, Path] | None = None
    for regime in REGIME_NAMES:
        pointer = _champion_pointer(base_dir, regime)
        if pointer is None:
            continue
        try:
            data = json.loads(pointer.read_text(encoding="utf-8"))
            if not isinstance(data, dict):
                continue
            raw_updated = data.get("updated_at", 0.0)
            updated = float(raw_updated) if raw_updated is not None else 0.0
        except (OSError, ValueError, TypeError):
            continue
        if best is None or updated > best[0]:
            best = (updated, pointer)
    return best[1] if best is not None else None


def _checkpoint_from_pointer(pointer: Path) -> Path | None:
    try:
        data = json.loads(pointer.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None
    if not isinstance(data, dict):
        return None
    raw_path = data.get("checkpoint_path", "")
    if not isinstance(raw_path, str) or not raw_path:
        return None
    checkpoint = Path(raw_path)
    return checkpoint if checkpoint.is_file() else None


def _download_hf_checkpoint(repo_id: str) -> Path | None:
    """Best-effort Hub download of a regime repo's checkpoint.pt."""
    try:
        from huggingface_hub import hf_hub_download
    except ImportError:
        log.warning("[WARMSTART] huggingface_hub not installed; cannot fetch %s", repo_id)
        return None
    try:
        return Path(hf_hub_download(repo_id=repo_id, filename="checkpoint.pt"))
    except Exception as exc:  # noqa: BLE001 - Hub misses degrade to fresh init
        log.warning("[WARMSTART] HF download from %s failed: %s", repo_id, exc)
        return None


def resolve_warmstart(spec: str, base_dir: Path | str = "runs") -> dict[str, torch.Tensor] | None:
    """`warmstart_from` spec -> a model state_dict; None degrades to fresh init."""
    base = Path(base_dir)
    checkpoint: Path | None = None
    # A spec naming an EXISTING local file is always a local path, even when it
    # contains "/" (absolute POSIX paths do) - without this check such specs
    # were mis-routed into the HF downloader (test_direct_path_spec).
    if Path(spec).is_file():
        checkpoint = Path(spec)
    elif spec.startswith("hf:") or "/" in spec:
        checkpoint = _download_hf_checkpoint(spec.removeprefix("hf:"))
    elif spec == "champion":
        pointer = _newest_champion_pointer(base)
        checkpoint = _checkpoint_from_pointer(pointer) if pointer else None
    elif spec in REGIME_NAMES:
        pointer = _champion_pointer(base, spec)
        checkpoint = _checkpoint_from_pointer(pointer) if pointer else None
    else:
        candidate = Path(spec)
        checkpoint = candidate if candidate.is_file() else None

    if checkpoint is None:
        log.warning("[WARMSTART] spec '%s' resolved to nothing; training from scratch", spec)
        return None
    try:
        data = torch.load(checkpoint, map_location="cpu", weights_only=False)
    except Exception:  # noqa: BLE001 - corrupt/partial checkpoints degrade to fresh init
        log.warning("[WARMSTART] checkpoint %s unreadable; training from scratch", checkpoint)
        return None
    state = data.get("model_state") if isinstance(data, dict) else None
    if state is None:
        log.warning("[WARMSTART] checkpoint %s has no model_state", checkpoint)
        return None
    log.info("[WARMSTART] loaded weights from %s (spec '%s')", checkpoint, spec)
    return state  # type: ignore[return-value]
