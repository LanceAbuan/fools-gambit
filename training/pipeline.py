"""WP-C training pipeline v2 â€” the self-play -> optimize -> gate loop.

Orchestrates (all CPU-safe; CUDA used when available):
  1. regime config + lineage (`runs/<regime>/<run-id>/`, Â§5.2)
  2. data collection via the regime's provider (FS-3) â€” parallel games feed the
     queued evaluator (`training.evaluator`, FS-4) when parallel_games > 1
  3. replay-buffer sampling + optimization (reuses legacy `TrainingBuffer`)
  4. wall-clock checkpoint ladder + arena gating (Â§5.1, `ladder.py`)
  5. arena ledger JSONL + metrics feed (`ledger.py`)
  6. resumable state at every checkpoint (FS-5, `resume.py`) + per-regime HF
     upload (`hf.py`) + the FS-6 training journal (`journal.py`)

`scripts/train.py` is a thin CLI over `run_training`; tests import it directly.
Profiles are dataclasses â€” `smoke` finishes in well under two minutes on CPU,
`night` is the real run the orchestrator starts.
"""
from __future__ import annotations

import contextlib
import copy
import hashlib
import json
import logging
import math
import os
import threading
import time
from collections.abc import Callable, Sequence
from dataclasses import asdict, dataclass, field, replace
from datetime import UTC, datetime
from pathlib import Path
from typing import BinaryIO, Literal

import numpy as np
import torch

from server.persistence import DEFAULT_INITIAL_FEN

from .durability import fsync_directory
from .ema import EmaWeights
from .encoder import ENCODER_VERSION, NUM_PLANES, NUM_PLANES_V2
from .eval_scoring import load_cached_eval_set, resolve_eval_set_path
from .eval_set import build_eval_set, load_eval_set_manifest, score
from .evaluator import QueuedNNEvaluator
from .gate_events import GateEventInputs, build_gate_journal_event
from .glicko import GlickoRating, match_honesty
from .heartbeat import HEARTBEAT_FILENAME, write_heartbeat
from .hf import upload_checkpoint
from .journal import TrainingJournal
from .ladder import (
    Arena,
    LadderConfig,
    MatchGameRecord,
    MatchResult,
    PromotionDecision,
    decide_promotion,
    due_snapshot_minutes,
    finalize_promotion,
    update_elo,
    update_match_pair,
)
from .ledger import ArenaLedger, LedgerEntry, MetricsWriter, recompute_elos, recompute_glickos
from .model import NUM_POLICY_MOVES_V2, GambitNet, ModelConfig
from .openings import gate_opening_seed
from .regimes import (
    MAX_PARALLEL_GAMES,
    MIN_PARALLEL_GAMES,
    RegimeConfig,
    RunPaths,
    build_data_provider,
    create_run,
    get_regime,
    update_run_metadata,
)
from .replay_backend import EngineReplayBackend
from .resume import (
    ResumeIdentityError,
    iter_run_state_candidates,
    profile_signature,
    resolve_warmstart,
    restore_run_state,
    save_run_state,
    validate_profile_signature,
)
from .rust_workers import (
    CLAIM_KEY,
    ModelPointer,
    ModelPointerError,
    ack_spool_claims_status,
    claim_names,
    collect_from_spool,
    export_model_to_onnx,
    prune_exported_models,
    prune_processed_games,
    purge_stale_games,
    read_model_pointer,
    record_to_selfplay_result,
    recover_spool_claims_status,
    reject_spool_claims_status,
)
from .selfplay import (
    ArenaConfig,
    BatchNNEvaluator,
    Evaluator,
    SearchConfig,
    SelfPlayConfig,
    SelfPlayResult,
    StreamContext,
)
from .tablebase import TablebaseCorrector
from .torch_learner import TorchLearner, replay_batch_from_legacy
from .trainer import TrainingBuffer, wdl_targets

log = logging.getLogger(__name__)
# Cached frozen eval-set tensors; scoring reloads only when the path changes.
_eval_cache: dict[str, object] = {}

CHAMPION_FILENAME = "champion.json"
GATE_PENDING_FILENAME = "gate_pending.json"
# OPS-001: background heartbeat cadence while a stage is in progress.
HEARTBEAT_INTERVAL_SECONDS = 60.0
# Conservative claim distance for a carry claim whose buffer position is
# unknown: far outside any persisted window, so it is withheld not acked.
_UNKNOWN_CLAIM_DISTANCE = 1 << 62


@dataclass(frozen=True)
class LRStepSchedule:
    """Step learning-rate decay on ABSOLUTE iteration milestones (WP-A).

    The LR for iteration `i` is ``base_lr * gamma ** (#milestones <= i)``.
    Because the rung depends only on the absolute iteration number â€” never on
    steps-since-start â€” the schedule is stable under `--resume` from any
    iteration: a run resumed at iteration 350 lands on exactly the rung it
    would have been on had it never stopped.

    `base_lr` is passed per call (the pipeline feeds the regime's
    `learning_rate`) so one schedule instance stays regime-agnostic.
    """

    milestones: tuple[int, ...]
    gamma: float = 0.5

    def __post_init__(self) -> None:
        if self.gamma <= 0 or self.gamma > 1.0:
            raise ValueError(f"gamma must be in (0, 1], got {self.gamma}")
        if any(m < 0 for m in self.milestones) or list(self.milestones) != sorted(set(self.milestones)):
            raise ValueError("milestones must be non-negative, strictly increasing integers")

    def lr_at(self, iteration: int, base_lr: float) -> float:
        """LR for `iteration`: one gamma decay per milestone already reached."""
        decayed = sum(1 for milestone in self.milestones if iteration >= milestone)
        return base_lr * (self.gamma**decayed)

    def to_dict(self) -> dict[str, object]:
        return {"milestones": list(self.milestones), "gamma": self.gamma}

    @classmethod
    def from_dict(cls, data: dict[str, object]) -> LRStepSchedule:
        return cls(
            milestones=tuple(int(m) for m in data["milestones"]),  # type: ignore[arg-type]
            gamma=float(data["gamma"]),  # type: ignore[arg-type]
        )


@dataclass(frozen=True)
class TrainingProfile:
    """One runnable slice of training. `smoke` for CI/sanity, `night` for real."""

    name: str
    model: ModelConfig
    regime: str = "scratch"
    iterations: int = 2
    games_per_iteration: int = 2
    max_plies: int = 8
    # Plies that use temperature sampling before switching to argmax. The old
    # hard-coded max_plies made every Python-backend game sample at tau=1 for
    # its entire length. Smoke's max_plies=8 keeps its historical behavior via
    # the min() at the call site; real profiles get a finite exploration window.
    temperature_plies: int = 30
    # TRN-004: value target for ply-capped games. Real training uses the
    # per-ply MCTS root value (Rust soft-Z parity); direct SelfPlayConfig
    # callers default to the legacy "draw" label for bit-identity.
    censored_value_policy: Literal["draw", "root"] = "root"
    sims: int = 2
    train_steps: int = 2
    batch_size: int = 8
    min_examples: int = 4
    # 100k examples of 104x8x8 fp32 planes = ~2.7 GB in RAM plus ~1.9 GB for
    # policies. With the 4 GB Windows pagefile and the CUDA fleet that is the
    # difference between training and `buffer.sample()` dying on a 1.3 MB
    # allocation (2026-11-27 crash loop). 40k keeps ~2.5x its own batch size of
    # fresh rows and fits the commit budget; `buffer_size` is now a drift-warn
    # resume key (a memory knob, not run identity).
    buffer_size: int = 40_000
    ladder: LadderConfig = field(default_factory=LadderConfig)
    seed: int | None = 0
    snapshot_every_iteration: bool = False  # smoke: gate every iteration
    # Durability, independent of the gate: save a checkpoint + resumable state
    # every N iterations even when the ladder snapshot is not due. Checkpoints
    # used to exist ONLY on the gate cadence (90 min here), so a crash between
    # gates lost everything since the last snapshot - unacceptable at 14
    # iterations/hr. 0 disables the extra writes.
    checkpoint_every_iterations: int = 0
    parallel_games: int | None = None  # None -> RegimeConfig.parallel_games
    stream_games: bool | None = None  # None -> RegimeConfig.stream_moves (FS-6b)
    # WP-A: optional step-decay LR schedule (milestones on ABSOLUTE iterations).
    # None -> the regime's constant `learning_rate` exactly as before, so every
    # pre-existing profile (smoke, night) keeps its behavior byte-identical.
    lr_schedule: LRStepSchedule | None = None
    # WP-F C5: which MCTS engine runs self-play/arena searches. The default
    # stays "python" (MCTSSearch) until the C6 gates justify flipping it;
    # "rust" routes through training.rust_search.RustMCTSSearch.
    search_backend: str = "python"
    # WP-H H5: self-play game source. "python" (default - every pre-H4
    # profile and the live run keep byte-identical behavior) collects
    # games in-process via the regime provider; "rust_workers" drains a
    # spool directory of games played by external
    # gambit_core.selfplay_game worker processes (training.rust_workers).
    # The default stays "python" until the H6 gates justify a flip.
    selfplay_backend: str = "python"
    # WP-H H4: worker spool directory override. None -> "<run root>/spool"
    # (per-run lineage dir; workers get the same path from the launcher).
    spool_dir: str | None = None
    # M3: enable the Rust board/encoder fast path for this profile. Off by
    # default so existing profiles keep their exact Python semantics.
    use_fastpath: bool = False
    # WP-H H4: how long one iteration blocks for worker games before
    # proceeding with a shortfall (the min_examples guard skips training
    # until the buffer is viable). Not part of the resume signature.
    spool_timeout_s: float = 600.0
    # Frozen eval-set scoring cadence (0 = off). See training/eval_set.py: the
    # live-buffer metrics are not comparable across iterations, this is.
    eval_every: int = 0
    eval_set_path: str | None = None
    gate_every_iterations: int = 0
    # WP4: exponential moving average of the weights (0 = disabled). The
    # EMA is exported to the workers and used as the gate candidate once
    # iteration >= ema_min_iteration (early EMA still carries weak weights).
    ema_decay: float = 0.0
    ema_min_iteration: int = 2000
    # WP10: optimizer package (all defaults = legacy behavior).
    optimizer_kind: str = "adam"   # "adam" (legacy) | "adamw"
    weight_decay: float = 0.0
    grad_clip: float = 0.0          # 0 = off
    lr_warmup_steps: int = 0        # linear warmup from ~0 over N steps
    lr_cosine: bool = False         # cosine decay base_lr -> floor over the run
    lr_floor_ratio: float = 0.01
    base_lr: float | None = None    # override the regime learning rate
    # WP8: directory with Syzygy 3-4-5 WDL tables. When set, <=5-man rows
    # get perfect tablebase value targets. None = disabled.
    # Syzygy tablebase correction is currently applied on Rust spool intake
    # only (record_to_selfplay_result); Python providers ignore this override.
    tb_path: str | None = None
    # Public training-game archive (self-play + champion gate games). Off by
    # default so smoke/tests stay isolated; the night launcher enables it.
    archive_games: bool = False
    archive_selfplay: bool = True
    archive_decisive_only: bool = True
    archive_db_path: str | None = None

    def __post_init__(self) -> None:
        """WP-H H5: validate the backend selector at construction time."""
        if self.optimizer_kind not in ("adam", "adamw"):
            raise ValueError(
                f"optimizer_kind must be 'adam' or 'adamw', got {self.optimizer_kind!r}"
            )
        if self.selfplay_backend not in ("python", "rust_workers"):
            raise ValueError(
                f"selfplay_backend must be 'python' or 'rust_workers', "
                f"got {self.selfplay_backend!r}"
            )
        if self.selfplay_backend == "rust_workers":
            if self.model.in_channels != NUM_PLANES_V2:
                raise ValueError(
                    "selfplay_backend='rust_workers' requires the 104-plane v2 "
                    f"encoder model, got in_channels={self.model.in_channels}"
                )
            if self.model.value_head != "wdl":
                raise ValueError(
                    "selfplay_backend='rust_workers' requires the WDL value head "
                    f"(value_head='wdl'), got value_head={self.model.value_head!r}"
                )
            if self.model.policy_moves != NUM_POLICY_MOVES_V2:
                raise ValueError(
                    "selfplay_backend='rust_workers' requires the 4672-move policy "
                    f"head, got policy_moves={self.model.policy_moves}"
                )
            if self.censored_value_policy != "root":
                raise ValueError(
                    "selfplay_backend='rust_workers' emits root-value labels for "
                    "ply-capped games; censored_value_policy must be 'root', got "
                    f"{self.censored_value_policy!r}"
                )
        if self.model.in_channels == NUM_PLANES_V2:
            # The Rust search bridge passes leaf FENs without move history, so
            # a v2 (104-plane) evaluator would see zeroed history planes.
            if self.search_backend == "rust":
                raise ValueError(
                    "search_backend='rust' does not support the 104-plane v2 encoder "
                    "yet (leaf history is dropped by the FEN bridge)"
                )
            if self.ladder.arena.search_backend == "rust":
                raise ValueError(
                    "ladder.arena.search_backend='rust' does not support the "
                    "104-plane v2 encoder yet"
                )
        if self.temperature_plies < 0:
            raise ValueError(
                f"temperature_plies must be >= 0, got {self.temperature_plies!r}"
            )
        if self.censored_value_policy not in ("draw", "root"):
            raise ValueError(
                "censored_value_policy must be 'draw' or 'root', "
                f"got {self.censored_value_policy!r}"
            )
        if not 0.0 <= self.ema_decay < 1.0:
            raise ValueError(
                f"ema_decay must be in [0, 1), got {self.ema_decay!r}"
            )
        if self.ema_min_iteration < 0:
            raise ValueError(
                f"ema_min_iteration must be >= 0, got {self.ema_min_iteration!r}"
            )
        if self.parallel_games is not None and not (
            MIN_PARALLEL_GAMES <= self.parallel_games <= MAX_PARALLEL_GAMES
        ):
            raise ValueError(
                f"parallel_games must be in [{MIN_PARALLEL_GAMES}, {MAX_PARALLEL_GAMES}], "
                f"got {self.parallel_games}"
            )


SMOKE_PROFILE = TrainingProfile(
    name="smoke",
    model=ModelConfig(in_channels=NUM_PLANES, num_blocks=2, filters=32),
    regime="scratch",
    iterations=2,
    games_per_iteration=2,
    max_plies=8,
    sims=2,
    train_steps=2,
    batch_size=8,
    min_examples=4,
    ladder=LadderConfig(arena=ArenaConfig(num_simulations=2, max_plies=8, games=2)),
    seed=0,
    snapshot_every_iteration=True,
)

NIGHT_PROFILE = TrainingProfile(
    name="night",
    model=ModelConfig(in_channels=NUM_PLANES, num_blocks=10, filters=128, value_channels=32, value_fc=512),
    regime="scratch",
    iterations=1000,
    games_per_iteration=32,
    max_plies=200,
    sims=400,
    train_steps=64,
    batch_size=256,
    min_examples=64,
    ladder=LadderConfig(arena=ArenaConfig(num_simulations=128, max_plies=200, games=16)),
    seed=None,
    parallel_games=16,
)

# WP-A: throughput knobs on top of `night` â€” the live run's profile is NOT
# edited in place (its on-disk state must stay resumable byte-identically).
# Changes: parallel_games 16->32 (exactly at MAX_PARALLEL_GAMES), sims
# 400->600, train_steps 64->96, batch_size 256->512, min_examples 64->128,
# plus the step-decay LR schedule (x0.5 at iterations 200/400/600/800).
# The arena stays at the section 5.1 reduced settings (128 sims / 16 games).
#
# WP-D (AMENDED â€” B3 capacity bump DEFERRED, orchestrator decision): the v2
# net stays 10 blocks x 128 filters. Residual conv shapes depend on the
# filter count ([128,128,3,3] vs [160,160,3,3]), so a 12x160 tower could not
# accept the v1 tower's weights and the warm-start would be impossible; at
# ~750 absolute Elo the transferable knowledge outweighs fresh capacity.
# Capacity can rise at a future generation once the loop is proven. What v2
# changes: the 104-channel encoder (WP-B) and the W/D/L value head (WP-C).
NIGHT_V2_PROFILE = replace(
    NIGHT_PROFILE,
    name="night-v2",
    model=ModelConfig(
        in_channels=NUM_PLANES_V2,
        num_blocks=10,
        filters=128,
        value_channels=32,
        value_fc=512,
        value_head="wdl",
    ),
    parallel_games=32,
    sims=600,
    use_fastpath=True,
    # GPU utilisation fix (2026-11-24): a 64-game iteration costs ~25 min of
    # fleet time but only ~11 s of GPU (96 steps x 512). 288 was tried and
    # REVERTED the same evening: with the fleet at ~600 games/hr an iteration
    # only drains the half-batch minimum (~34 games), so 288 steps on 34 fresh
    # games is ~12 passes over them while replaying a saturated 100k buffer -
    # policy_ce climbed 1.08 -> 1.95 and loss 1.46 -> 2.05 over 25 iterations.
    # 96 steps keeps the data:update ratio that was stable all evening; the GPU
    # now has headroom for a bigger NETWORK (WP11) rather than more passes over
    # the same rows.
    train_steps=96,
    # 2026-11-24 rebalance: the fleet produces ~150 games/hr and the drain is
    # newest-first, so a 64-game iteration consumes fresh data twice as fast
    # and trains on more positions per cycle.
    games_per_iteration=64,
    batch_size=512,
    min_examples=128,
    # Sequential search (--search-batch 1, E1 verdict) halves the fleet's game
    # rate, so a 10-minute drain only fills ~11-20 of the 32 games an iteration
    # wants and trains on a starved batch. Wait up to 30 minutes instead.
    spool_timeout_s=1800.0,
    # Frozen eval set (training/eval_set.py): the comparable progress series.
    # 0 disables; path None -> <run root>/eval_set.npz.
    eval_every=1,
    eval_set_path=None,
    # Gate cadence in ITERATIONS (0 = wall-clock markers only). Restart-safe,
    # unlike ladder.markers_minutes which measures process uptime.
    gate_every_iterations=20,
    # LR (2026-11-27): restored to 3e-4 after the bench/head-to-head session.
    # The earlier drift investigation (1e-3 -> 3e-4 -> 1e-4, effective 2.5e-5)
    # showed the CE climb was NOT learning-rate driven, so the floor was too
    # conservative: at 2.5e-5 the net was annealing, not learning. 3e-4 with the
    # step schedule (halving at 200/400/600/800) is the defensible default.
    base_lr=3e-4,
    # Durability (2026-11-24): the ladder gate is the only thing that used to
    # write a checkpoint, and it runs every 90 min - at ~14 iterations/hr that
    # is ~20 iterations of unsaved progress. A plain checkpoint+state every 4
    # iterations (~17 min) bounds the loss without running the gate.
    checkpoint_every_iterations=4,
    lr_schedule=LRStepSchedule(milestones=(200, 400, 600, 800), gamma=0.5),
    # WP-F C5: the flag is wired end-to-end; the default stays python
    # (flipping is a separate, measured decision after the C6 gates).
    search_backend="python",
    # WP-H flip (2026-11-24, user go): self-play games come from the Rust
    # worker fleet via the spool (2.6x games/hr measured); the arena/gate
    # stays on the python search path per the flip procedure.
    selfplay_backend="rust_workers",
    # Gate throughput (2026-11-24): the 16 title games are independent -
    # run them 8-way concurrently, on the RUST search backend (arena leaf
    # evaluation is history-free exactly like the python path, so fidelity is
    # unchanged; ~10x faster), and only every ~90 min (the champion rarely
    # changes within one iteration - gating every iteration was 60-90% of the
    # cycle). Decision math is unchanged.
    ladder=replace(
        NIGHT_PROFILE.ladder,
        # Gate (2026-11-27): re-enabled after an end-to-end verification run.
        # 32 games, 96 sims, parallel=8, NO SPRT early stop (SPRT silently
        # forces Arena.match onto the sequential path, which turned every gate
        # into ~2 h). Verified with scripts/verify_gate.py: 32 games complete in
        # ~16 min and the match returns a real MatchResult.
        markers_minutes=(180.0,),
        repeat_every_minutes=180.0,
        min_games=32,
        min_decisive_games=8,
        arena=replace(
            NIGHT_PROFILE.ladder.arena,
            games=32,
            num_simulations=96,
            parallel=8,
            sprt_early_stop=False,
            # PYTHON search path, not rust: the rust arena bridge hands leaves to
            # the encoder as bare FENs with no move stack, so a v2 net sees 76 of
            # its 104 planes zeroed (prev-position, deep history, repetition) -
            # i.e. the gate would evaluate a different function than the one
            # trained and served. Slower, but apples-to-apples.
            search_backend="python",
        ),
    ),
)


# NIGHT_V3_PROFILE: applied optimization pass for the next fresh run.
# NIGHT_V2_PROFILE stays byte-identical so the currently running
# night-v2-2026-12-09d can still resume its saved state (resume identity).
# Changes vs night-v2:
# * EMA checkpoint/export weights enabled once the net has warmed up, so gates
#   and exports use the smoothed shadow instead of raw live weights.
# * Less gate overhead: markers every 720 min (12 h) and iteration gate every
#   20; the old 180-min marker cadence spent ~40 min per gate (about a fifth
#   of wall-clock) while noisy 32-game gates still fired every few hours.
# * 64 optimizer steps/iteration instead of 96: 96*512 samples over a 40k
#   buffer was >1.2 passes/iteration, while 64 steps is ~0.8 passes and
#   reduces replay overfit pressure (buffer stays 40k — the 100k memory
#   experiment previously crashed the 4 GB pagefile box).
# * Restores full 600 self-play sims (do not override to 100 in a launcher)
#   and keeps the rust_workers backend / v2 104-plane WDL net / fastpath.
NIGHT_V3_PROFILE = replace(
    NIGHT_V2_PROFILE,
    name="night-v3",
    selfplay_backend="rust_workers",
    sims=600,
    train_steps=64,
    ema_decay=0.999,
    ema_min_iteration=20,
    gate_every_iterations=20,
    ladder=replace(
        NIGHT_V2_PROFILE.ladder,
        markers_minutes=(720.0,),
        repeat_every_minutes=720.0,
    ),
)


@dataclass
class RunSummary:
    """What one `run_training` invocation produced."""

    run_id: str
    regime: str
    root: Path
    checkpoints: list[str] = field(default_factory=list)
    champion: str | None = None
    elo: float | None = None
    games_played: int = 0
    arena_games: int = 0
    steps: int = 0
    final_loss: float | None = None
    elapsed_seconds: float = 0.0
    games_per_hour: float | None = None
    iterations_completed: int = 0
    resumed: bool = False


def _utc_run_id() -> str:
    return datetime.now(UTC).strftime("%Y%m%d-%H%M%S")


# WP-B: which encoder layout a model consumes, by its input plane count. The
# stamp is DERIVED from model.config.in_channels (never hardcoded per run) so
# the current 29-plane runs stamp encoder_version=1 honestly and a future v2
# profile stamps 2 automatically. NUM_PLANES_V2 (=104) and ENCODER_VERSION
# (=2) are re-exported here from training.encoder â€” the plan's constants.
_ENCODER_VERSION_BY_PLANES: dict[int, int] = {NUM_PLANES: 1, NUM_PLANES_V2: ENCODER_VERSION}


def encoder_version_for(in_channels: int) -> int:
    """Encoder layout version for a model with `in_channels` input planes (WP-B)."""
    try:
        return _ENCODER_VERSION_BY_PLANES[int(in_channels)]
    except KeyError:
        raise ValueError(
            f"unknown encoder plane count {in_channels}; expected one of "
            f"{sorted(_ENCODER_VERSION_BY_PLANES)}"
        ) from None


def _atomic_write_bytes(path: Path, write_fn: Callable[[BinaryIO], None]) -> None:
    """Write `path` atomically: sibling temp file, flush+fsync, `os.replace`.

    The previous file at `path` (if any) is untouched until the replace, so a
    failed write/fsync/replace leaves the last valid artifact in place and the
    temp file is removed. Callers that need the new artifact to be *readable*
    (checkpoints) verify the temp file before the replace.
    """
    tmp = path.with_name(path.name + ".tmp")
    try:
        with open(tmp, "wb") as fh:
            write_fn(fh)
            fh.flush()
            os.fsync(fh.fileno())
        os.replace(tmp, path)
    except BaseException:
        with contextlib.suppress(OSError):
            tmp.unlink()
        raise


def _unique_checkpoint_tag(
    checkpoints_dir: Path,
    base_tag: str,
    iteration: int,
    taken: Sequence[str] = (),
) -> str:
    """Return a tag whose checkpoint file does not exist yet.

    A no-progress iteration (e.g. an empty self-play shortfall where training
    is skipped) otherwise reuses the previous step/game-derived tag and
    overwrites a checkpoint that the ledger or champion pointer may still
    reference.
    """
    taken_set = set(taken)
    candidate = base_tag
    suffix = 0
    while candidate in taken_set or (checkpoints_dir / f"{candidate}.pt").exists():
        suffix += 1
        candidate = (
            f"{base_tag}-i{iteration:04d}"
            if suffix == 1
            else f"{base_tag}-i{iteration:04d}-{suffix}"
        )
    return candidate


def _save_checkpoint(
    model: GambitNet,
    path: Path,
    tag: str,
    regime: str,
    run_id: str,
    step: int,
    games: int,
) -> None:
    """Write a checkpoint atomically, verify it, then publish it.

    The temp file is written, fsynced, and reload-verified BEFORE
    ``os.replace`` moves it into place. A torn/corrupt write therefore cannot
    destroy the previous valid checkpoint, and ``_save_champion`` (called only
    after a successful return) can never publish an unreadable artifact.
    """
    resolved = Path(path)
    resolved.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "model_state": model.state_dict(),
        "config": model.config.to_dict(),
        "tag": tag,
        "regime": regime,
        "run_id": run_id,
        "step": step,
        "games": games,
        # WP-B: encoder-layout stamp - derived from the model input planes
        # (29 -> v1, 104 -> v2) so loaders can branch without guessing
        # (WP-D warm-start reads this).
        "in_channels": int(model.config.in_channels),
        "encoder_version": encoder_version_for(model.config.in_channels),
        # WP-C: value-head layout stamp (scalar or wdl) - the loader
        # rebuilds the matching head from the checkpoint config dict.
        "value_head": model.config.value_head,
        "ts": time.time(),
    }
    tmp = resolved.with_name(resolved.name + ".tmp")
    try:
        with open(tmp, "wb") as fh:
            torch.save(payload, fh)
            fh.flush()
            os.fsync(fh.fileno())
        # Reload verification on the TEMP sibling: a bad artifact must never
        # replace the last good checkpoint. fork_rng keeps the verification
        # model's random init from perturbing the training RNG stream.
        data = torch.load(tmp, map_location="cpu", weights_only=False)
        config = ModelConfig.from_dict(data["config"])
        with torch.random.fork_rng(devices=[]):
            reloaded = GambitNet(config)
            reloaded.load_state_dict(data["model_state"])
        os.replace(tmp, resolved)
        fsync_directory(resolved.parent)
    except BaseException:
        with contextlib.suppress(OSError):
            tmp.unlink()
        log.exception(
            "[CKPT] %s failed write/reload verification; previous artifact preserved",
            resolved,
        )
        raise
    log.info("[CKPT] saved %s", resolved)


def _journal_has_gate_event(
    journal: object,
    *,
    run_id: str,
    checkpoint: str,
    opponent: str,
) -> bool:
    """True when this gate's arena event is already journaled.

    A crash after the journal append but before the resumable state save
    replays the same gate; without this guard the feed shows the arena
    twice. Only the tail is scanned because a replay happens immediately.
    """

    read = getattr(journal, "read", None)
    if read is None:
        return False
    for event in read(limit=5000):
        if (
            event.get("kind") == "arena"
            and event.get("run_id") == run_id
            and event.get("checkpoint") == checkpoint
            and event.get("opponent") == opponent
        ):
            return True
    return False


def _journal_max_game_slot(journal: TrainingJournal, run_id: str) -> int:
    """Highest journal game slot already emitted for ``run_id`` (-1 when none).

    Scans the active journal and its rotated backups line-by-line so resume can
    advance the slot cursor past slots that were streamed before a crash but
    never persisted in run state.
    """
    if not run_id:
        return -1
    paths = [journal.path]
    paths.extend(
        journal.path.with_name(f"{journal.path.name}.{index}")
        for index in range(1, max(int(journal.backup_count), 0) + 1)
    )
    best = -1
    for path in paths:
        try:
            with path.open("r", encoding="utf-8", errors="replace") as handle:
                for line in handle:
                    if '"game"' not in line or run_id not in line:
                        continue
                    try:
                        event = json.loads(line)
                    except ValueError:
                        continue
                    if not isinstance(event, dict) or event.get("run_id") != run_id:
                        continue
                    # Feeder-replayed games use their own source namespace and
                    # must not advance the trainer's slot cursor (missing source
                    # on legacy lines means trainer).
                    if (event.get("source") or "trainer") != "trainer":
                        continue
                    game = event.get("game")
                    if isinstance(game, int) and not isinstance(game, bool) and game > best:
                        best = game
        except OSError:
            continue
    return best


def _load_champion(
    checkpoint_path: Path, device: torch.device
) -> tuple[GambitNet, str, float] | None:
    """Load a champion checkpoint file; None when absent or incompatible.

    WP-C: the head layout branches on the checkpoint's config â€” a `wdl`
    checkpoint rebuilds with 3 value logits, a pre-WP-C `scalar` checkpoint
    (whose config dict lacks the `value_head` key) loads exactly as before
    via the `ModelConfig.value_head` default.
    """
    try:
        data = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
        config = ModelConfig.from_dict(data["config"])
        # Constructing the model consumes RNG. Resume restores the torch stream
        # before champion loading, so isolate this construction or the restored
        # RNG state is immediately perturbed.
        with torch.random.fork_rng(devices=[]):
            model = GambitNet(config).to(device)
            model.load_state_dict(data["model_state"])
        model.eval()
        raw_tag = data.get("tag")
        tag = raw_tag if isinstance(raw_tag, str) and raw_tag else checkpoint_path.stem
        raw_elo = data.get("elo", 800.0)
        elo = 800.0 if raw_elo is None else float(raw_elo)
        if not math.isfinite(elo):
            raise ValueError(f"non-finite champion elo {elo!r}")
    except Exception:
        log.warning(
            "[CHAMPION] could not load %s; treating as no champion",
            checkpoint_path,
            exc_info=True,
        )
        return None
    log.info("[CHAMPION] loaded %s (value_head=%s)", checkpoint_path.name, config.value_head)
    return model, tag, elo


def _champion_snapshot(
    checkpoint_path: Path, device: torch.device, live_model: GambitNet
) -> GambitNet:
    """Materialize the champion as a FROZEN model (audit F-1).

    Reloads the checkpoint that was just saved -- the same loading path
    champion.json serving uses -- so every subsequent gate plays an independent
    snapshot whose weights cannot drift with training. If the file is
    unreadable (should not happen immediately after a successful save) a deep
    copy is used instead. Aliasing the live model is never acceptable: an
    aliased champion keeps learning in place and then plays ITSELF in the
    arena, pinning every gate at 0.5 and making promotion impossible.
    """
    loaded = _load_champion(checkpoint_path, device)
    if loaded is None:
        log.warning(
            "[GATE] checkpoint %s unreadable; snapshotting the live model via deep copy",
            checkpoint_path,
        )
        frozen = copy.deepcopy(live_model)
    else:
        frozen = loaded[0]
    frozen.eval()
    for parameter in frozen.parameters():
        parameter.requires_grad_(False)
    return frozen


def _load_champion_pointer(champion_file: Path) -> tuple[Path, float, dict[str, float] | None]:
    """Read champion.json -> (checkpoint path, elo, glicko dict | None).

    The glicko key is U9-additive; pointers written before it existed load
    as (path, elo, None) and the caller falls back to other seeds.
    """
    try:
        data = json.loads(champion_file.read_text(encoding="utf-8"))
    except (OSError, ValueError, RecursionError):
        return None
    if not isinstance(data, dict):
        log.warning("[CHAMPION] pointer %s is not a JSON object; ignoring", champion_file)
        return None
    raw_path = data.get("checkpoint_path")
    if not isinstance(raw_path, str) or not raw_path:
        log.warning("[CHAMPION] pointer %s has no checkpoint_path; ignoring", champion_file)
        return None
    path = Path(raw_path)
    if not path.exists():
        log.warning("[CHAMPION] pointer %s missing checkpoint %s", champion_file, path)
        return None
    raw_elo = data.get("elo", 800.0)
    try:
        elo = 800.0 if raw_elo is None else float(raw_elo)
    except (TypeError, ValueError):
        log.warning("[CHAMPION] pointer %s has invalid elo; ignoring", champion_file)
        return None
    if not math.isfinite(elo):
        log.warning("[CHAMPION] pointer %s has non-finite elo; ignoring", champion_file)
        return None
    glicko = data.get("glicko")
    return path, elo, glicko if isinstance(glicko, dict) else None


def _apply_warmstart(
    model: GambitNet, regime: RegimeConfig, base_dir: Path
) -> bool:
    """FS-3: hybrid/finetune weight init. False = degraded to fresh init."""
    if not regime.warmstart_from:
        return False
    weights = resolve_warmstart(regime.warmstart_from, base_dir)
    if weights is None:
        return False
    try:
        model.load_state_dict(weights)
    except (RuntimeError, KeyError) as exc:
        log.warning(
            "[WARMSTART] weights from '%s' do not fit this architecture (%s); fresh init",
            regime.warmstart_from,
            exc,
        )
        return False
    log.info("[WARMSTART] regime '%s' initialized from '%s'", regime.name, regime.warmstart_from)
    return True


def _apply_init_checkpoint(model: GambitNet, path: Path) -> None:
    """WP-D: seed a FRESH run's model weights from an explicit checkpoint.

    Raises on an unreadable, architecture-incompatible or config-mismatched
    file: an explicit seed that silently degraded to random init would restart
    training from scratch without anyone noticing â€” the opposite of what the
    warm-start exists for. The optimizer is intentionally untouched (fresh
    Adam); v1 checkpoints carry no optimizer state and the restart starts a
    new Adam on the transferred weights (noted in the artifact metadata).
    """
    data = torch.load(path, map_location="cpu", weights_only=False)
    state = data.get("model_state") if isinstance(data, dict) else None
    if state is None:
        raise ValueError(f"init checkpoint {path} carries no model_state")
    saved_config = data.get("config")
    if isinstance(saved_config, dict):
        saved_in = int(saved_config.get("in_channels", -1))
        if saved_in != model.config.in_channels:
            raise ValueError(
                f"init checkpoint {path} is {saved_in}-plane; this run needs "
                f"{model.config.in_channels} â€” build the matching artifact "
                "with scripts/warmstart_v2.py"
            )
    model.load_state_dict(state)
    log.info(
        "[INIT] seeded model weights from %s (tag=%s, value_head=%s)",
        path,
        data.get("tag", "unknown"),
        model.config.value_head,
    )


def _apply_lr_schedule(
    optimizer: torch.optim.Optimizer,
    schedule: LRStepSchedule | None,
    iteration: int,
    base_lr: float,
) -> float:
    """Set the optimizer LR for `iteration`; returns the LR in effect (WP-A).

    With a schedule, the LR is a pure function of the ABSOLUTE iteration
    number (`LRStepSchedule.lr_at`), so `--resume` from any iteration lands on
    the correct rung. With no schedule (every pre-existing profile) the
    optimizer is left exactly as constructed â€” constant regime LR, untouched.
    """
    if schedule is None:
        if not optimizer.param_groups:
            return base_lr
        return float(optimizer.param_groups[0]["lr"])
    lr = schedule.lr_at(iteration, base_lr)
    for group in optimizer.param_groups:
        group["lr"] = lr
    return lr


def _iteration_lr(
    profile: TrainingProfile,
    steps_done: int,
    iteration: int,
    base_lr: float,
    total_iterations: int,
) -> float:
    """WP10: warmup -> (cosine | step-decay | constant), resume-stable."""
    base = profile.base_lr if profile.base_lr is not None else base_lr
    if profile.lr_warmup_steps > 0 and steps_done < profile.lr_warmup_steps:
        return base * max(steps_done + 1, 1) / profile.lr_warmup_steps
    if profile.lr_cosine:
        floor = base * profile.lr_floor_ratio
        progress = min(max(iteration / max(total_iterations - 1, 1), 0.0), 1.0)
        return floor + 0.5 * (base - floor) * (1.0 + math.cos(math.pi * progress))
    if profile.lr_schedule is not None:
        return profile.lr_schedule.lr_at(iteration, base)
    return base


def _worker_pointer_is_usable(pointer: ModelPointer, expected_version: int) -> bool:
    """True when latest.json matches the restored state version and its model file.

    A pointer is only trusted after the referenced ONNX file exists, is
    readable, and hashes to the pointer's recorded sha256, and its version
    matches the version corresponding to the restored training state.
    """
    if pointer.weight_version != expected_version:
        log.warning(
            "[RUST-EXPORT] pointer v%d does not match restored state v%d",
            pointer.weight_version,
            expected_version,
        )
        return False
    try:
        if not pointer.path.is_file():
            log.warning(
                "[RUST-EXPORT] pointer v%d names missing model file %s",
                pointer.weight_version,
                pointer.path,
            )
            return False
        digest = hashlib.sha256()
        with open(pointer.path, "rb") as handle:
            while block := handle.read(1 << 20):
                digest.update(block)
    except OSError as exc:
        log.warning(
            "[RUST-EXPORT] pointer v%d model file %s is unreadable: %s",
            pointer.weight_version,
            pointer.path,
            exc,
        )
        return False
    if digest.hexdigest() != pointer.sha256:
        log.warning(
            "[RUST-EXPORT] pointer v%d model file %s failed sha256 verification",
            pointer.weight_version,
            pointer.path.name,
        )
        return False
    return True


def _effective_profile_metadata(
    profile: TrainingProfile,
    *,
    regime: RegimeConfig,
    replay_backend: str,
    effective_parallel: int,
    effective_stream: bool,
    eval_set_path: Path,
) -> dict[str, object]:
    """Full effective profile + runtime overrides stamped into run.json."""
    # Round-trip through JSON so tuples/other containers compare equal to the
    # parsed run.json on resume (avoids rewriting metadata on every start).
    data: dict[str, object] = json.loads(json.dumps(asdict(profile)))
    data.update(
        {
            "effective_parallel_games": int(effective_parallel),
            "effective_stream_games": bool(effective_stream),
            "search_kind": regime.search_kind,
            "gumbel_candidates": regime.gumbel_candidates,
            "playout_randomization": regime.playout_randomization,
            "playout_cap_full_prob": regime.playout_cap_full_prob,
            "playout_cap_fast_fraction": regime.playout_cap_fast_fraction,
            "playout_cap_start_ply": regime.playout_cap_start_ply,
            "replay_backend": replay_backend,
            "encoder_version": encoder_version_for(profile.model.in_channels),
            "eval_set_path": str(eval_set_path),
        }
    )
    return data


def _bootstrap_eval_set(
    path: Path,
    buffer: object,
    profile: TrainingProfile,
    *,
    iteration: int,
    run_id: str,
    source: str = "replay_buffer",
) -> bool:
    """Freeze a missing eval set from the current replay buffer (once)."""
    if path.is_file():
        return True
    examples = list(buffer.buffer)  # type: ignore[attr-defined]
    if not examples:
        return False
    build_eval_set(
        examples,
        path,
        count=2048,
        seed=int(profile.seed or 0),
        metadata={
            "source": source,
            "run_id": run_id,
            "profile": profile.name,
            "iteration": int(iteration),
            "value_head": profile.model.value_head,
            "encoder_version": encoder_version_for(profile.model.in_channels),
            "encoder_planes": int(profile.model.in_channels),
        },
    )
    log.info(
        "[EVAL] froze eval set %s from %d replay examples (seed=%s)",
        path,
        len(examples),
        int(profile.seed or 0),
    )
    return True


def run_training(
    profile: TrainingProfile,
    run_id: str | None = None,
    base_dir: Path | str = "runs",
    data_dir: Path | str = "data",
    resume: str | bool = False,
    search_kind: str | None = None,
    playout_randomization: bool | None = None,
    init_checkpoint: str | Path | None = None,
    replay_backend: str = "legacy",
) -> RunSummary:
    """Run the full loop: collect -> optimize -> ladder -> arena -> ledger.

    `resume=True` resumes `run_id`; `resume="<run-id>"` resumes that run
    directly (FS-5): model weights, optimizer, replay buffer, RNG streams and
    the iteration counter are rebuilt from the run's persisted state.
    `init_checkpoint` (WP-D) seeds a FRESH run's weights from an explicit
    checkpoint file (e.g. the WP-D warm-start artifact); it is ignored on
    resume (a resumed run rebuilds its own weights) and raises on an
    incompatible file.

    `replay_backend="legacy"` (the default) keeps the numpy-global sampling
    stream. `"engine"` is the Phase F opt-in: the replay buffer samples from
    its own seeded stream, which changes draw sequences and is therefore
    only selected explicitly; its RNG state is persisted in run state.
    """
    if replay_backend not in ("legacy", "engine"):
        raise ValueError("replay_backend must be 'legacy' or 'engine'")
    started = time.monotonic()
    if profile.seed is not None:
        torch.manual_seed(profile.seed)
        np.random.seed(profile.seed)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    regime: RegimeConfig = get_regime(profile.regime)
    # U1/U2 CLI overrides: explicit flags beat the regime defaults so a regime
    # stays a swappable config rather than a hardcode (section 5.2).
    regime_overrides: dict[str, object] = {}
    if search_kind is not None:
        regime_overrides["search_kind"] = search_kind
    if playout_randomization is not None:
        regime_overrides["playout_randomization"] = playout_randomization
    if regime_overrides:
        regime = replace(regime, **regime_overrides)
    is_resume = bool(resume)
    resume_id = resume if isinstance(resume, str) else None
    resolved_run_id = resume_id or run_id or _utc_run_id()
    run_root_preview = Path(base_dir) / regime.name / resolved_run_id
    effective_parallel = (
        profile.parallel_games if profile.parallel_games is not None else regime.parallel_games
    )
    effective_stream = (
        profile.stream_games if profile.stream_games is not None else regime.stream_moves
    )
    eval_set_file = resolve_eval_set_path(profile.eval_set_path, run_root_preview)
    # Run metadata is updated AFTER resume state/profile validation below, so a
    # rejected resume cannot overwrite the lineage's prior provenance.
    paths: RunPaths = create_run(regime, resolved_run_id, base_dir)
    ledger = ArenaLedger(Path(data_dir) / "arena.jsonl")
    metrics = MetricsWriter(Path(data_dir) / "metrics.json")
    journal = TrainingJournal(Path(data_dir) / "train_log.jsonl")
    initial_lr = profile.base_lr if profile.base_lr is not None else regime.learning_rate
    replay_seed = (
        profile.seed
        if profile.seed is not None
        else int.from_bytes(
            hashlib.sha256(resolved_run_id.encode("utf-8")).digest()[:8], "big"
        )
    )

    def _new_play_rng() -> np.random.Generator:
        return (
            np.random.default_rng(profile.seed)
            if profile.seed is not None
            else np.random.default_rng()
        )

    def _new_model() -> GambitNet:
        return GambitNet(profile.model).to(device)

    def _new_optimizer(model_for_optimizer: GambitNet) -> torch.optim.Optimizer:
        if profile.optimizer_kind == "adamw":
            return torch.optim.AdamW(
                model_for_optimizer.parameters(),
                lr=initial_lr,
                weight_decay=profile.weight_decay,
                fused=(device.type == "cuda"),
            )
        return torch.optim.Adam(model_for_optimizer.parameters(), lr=initial_lr)

    def _new_buffer() -> TrainingBuffer | EngineReplayBackend:
        if replay_backend == "engine":
            return EngineReplayBackend(max_size=profile.buffer_size, seed=replay_seed)
        return TrainingBuffer(max_size=profile.buffer_size)

    play_rng = _new_play_rng()
    model = _new_model()
    optimizer = _new_optimizer(model)
    tb_corrector = TablebaseCorrector(profile.tb_path) if profile.tb_path else None
    buffer: TrainingBuffer | EngineReplayBackend = _new_buffer()
    if replay_backend == "engine":
        log.info("[REPLAY] engine backend (seed=%d)", replay_seed)
    # WP-B: encoder-layout stamp for every journal record this run writes.
    encoder_version = encoder_version_for(model.config.in_channels)

    champion_file = Path(base_dir) / regime.name / CHAMPION_FILENAME
    champion_tag: str | None = None
    champion_elo = profile.ladder.base_elo
    # U9: the champion lineage's Glicko-2 record (r, RD, sigma). Seeded from
    # (in order) the resumed run state, the ledger replay for the champion
    # tag, the champion.json pointer, then the default prior. Kept separate
    # from champion_elo: the Elo series keeps its exact old meaning.
    champion_glicko: GlickoRating | None = None

    # --- FS-5 resume: exact rebuild from persisted state -------------------
    arena_games_total = 0
    last_snapshot_minute = 0.0
    elapsed_offset_minutes = 0.0

    def _elapsed_minutes_now() -> float:
        return elapsed_offset_minutes + (time.monotonic() - started) / 60.0

    restored = None
    resumed_shadow_ema: dict[str, object] | None = None
    resumed_steps = 0
    resumed_games_played = 0
    resumed_spool_claims: object = None
    resumed_spool_claim_distances: dict[str, int] = {}
    resumed_requeued_claims: list[str] | None = None
    restored_buffer_omitted = False
    if is_resume:
        expected_signature = profile_signature(profile, regime)
        had_candidates = False
        last_error_type: type[Exception] | None = None
        last_error_message = ""
        for candidate_path, candidate_state in iter_run_state_candidates(paths):
            had_candidates = True
            candidate_model = _new_model()
            candidate_optimizer = _new_optimizer(candidate_model)
            candidate_buffer = _new_buffer()
            candidate_rng = _new_play_rng()
            try:
                saved_backend = candidate_state.get("replay_backend")
                if saved_backend is None:
                    # Pre-binding state: engine states carried replay_rng_state;
                    # those without it came from the legacy buffer and must not
                    # silently switch to a fresh engine RNG stream.
                    saved_backend = (
                        "engine"
                        if candidate_state.get("replay_rng_state") is not None
                        else "legacy"
                    )
                if saved_backend is not None and saved_backend != replay_backend:
                    raise ResumeIdentityError(
                        f"cannot resume run {resolved_run_id!r}: replay_backend "
                        f"{saved_backend!r} wrote the state, but resume requested "
                        f"{replay_backend!r}; the replay stream would change"
                    )
                saved_signature = candidate_state.get("profile_signature")
                if isinstance(saved_signature, dict):
                    validate_profile_signature(saved_signature, expected_signature)
                candidate_restored = restore_run_state(
                    candidate_state,
                    model=candidate_model,
                    optimizer=candidate_optimizer,
                    buffer=candidate_buffer,
                    play_rng=candidate_rng,
                )
                saved_spool_claims = candidate_state.get("spool_claims")
            except ResumeIdentityError:
                # Profile/backend mismatch is a run-identity failure, never a
                # corrupt-state fallback: an older state with missing keys
                # could otherwise silently restore different semantics.
                candidate_state = None
                candidate_model = None
                candidate_optimizer = None
                candidate_buffer = None
                candidate_rng = None
                saved_spool_claims = None
                raise
            except Exception as exc:  # noqa: BLE001 - try the older state
                last_error_type = type(exc)
                last_error_message = str(exc)
                log.error(
                    "[RESUME] state %s failed semantic restore: %s; trying older state",
                    candidate_path.name,
                    exc,
                )
                # Drop references before the next multi-GB state is loaded.
                candidate_state = None
                candidate_model = None
                candidate_optimizer = None
                candidate_buffer = None
                candidate_rng = None
                saved_spool_claims = None
                continue
            model = candidate_model
            optimizer = candidate_optimizer
            buffer = candidate_buffer
            play_rng = candidate_rng
            restored = candidate_restored
            # Extract the small fields still needed after restore, then drop
            # the raw state payload (buffer_npz bytes, CPU model/optimizer
            # tensors) and loop references so ~1-2GB is not retained all run.
            resumed_spool_claims = saved_spool_claims
            resumed_shadow_ema = candidate_restored.ema_state
            resumed_steps = candidate_restored.steps
            resumed_games_played = candidate_restored.games_played
            resumed_spool_claim_distances = dict(candidate_restored.spool_claim_distances)
            resumed_requeued_claims = (
                list(candidate_restored.requeued_claims)
                if candidate_restored.requeued_claims is not None
                else None
            )
            restored_buffer_omitted = candidate_restored.buffer_omitted
            for heavy_key in (
                "buffer_npz",
                "buffer_examples",
                "model_state",
                "optimizer_state",
            ):
                candidate_state.pop(heavy_key, None)
            candidate_state = None
            candidate_restored = None
            saved_spool_claims = None
            log.info("[RESUME] restored from %s", candidate_path.name)
            break
        candidate_state = None
        if had_candidates and restored is None:
            assert last_error_type is not None
            raise last_error_type(last_error_message)
    if restored is not None:
        if init_checkpoint is not None:
            log.warning("[INIT] --init-checkpoint ignored on a resumed run (state rebuild wins)")
        iteration_start = restored.iterations_completed
        champion_tag = restored.champion_tag
        champion_elo = restored.champion_elo
        arena_games_total = restored.arena_games_total
        last_snapshot_minute = restored.last_snapshot_minute
        elapsed_offset_minutes = restored.elapsed_minutes
        if restored.champion_glicko is not None:
            champion_glicko = GlickoRating.from_dict(restored.champion_glicko)
            log.info(
                "[RESUME] champion glicko record r=%.1f rd=%.1f",
                champion_glicko.r,
                champion_glicko.rd,
            )
        log.info(
            "[RESUME] run %s continues at iteration %d (steps %d, games %d)",
            resolved_run_id,
            iteration_start,
            restored.steps,
            restored.games_played,
        )
        restored_journal_slots = restored.journal_slots
        restored_iteration_games = restored.iteration_games
        restored_iteration_collect_seconds = restored.iteration_collect_seconds
        restored_buffer_omitted = restored.buffer_omitted
        resumed_spool_claim_distances = dict(restored.spool_claim_distances)
        resumed_requeued_claims = restored.requeued_claims
    else:
        iteration_start = 0
        restored_journal_slots = 0
        restored_iteration_games = 0
        restored_iteration_collect_seconds = 0.0
        if is_resume:
            log.warning(
                "[RESUME] no persisted state for run %s â€” starting from iteration 0", resolved_run_id
            )
        if init_checkpoint is not None:
            # WP-D: the explicit seed wins over any regime warm-start spec â€”
            # a named artifact is the more specific instruction.
            _apply_init_checkpoint(model, Path(init_checkpoint))
        else:
            _apply_warmstart(model, regime, Path(base_dir))

    update_run_metadata(
        paths.meta_path,
        {
            "effective_profile": _effective_profile_metadata(
                profile,
                regime=regime,
                replay_backend=replay_backend,
                effective_parallel=effective_parallel,
                effective_stream=effective_stream,
                eval_set_path=eval_set_file,
            ),
            "profile_signature": profile_signature(profile, regime),
        },
    )

    # WP4 / TRN-006: construct EMA AFTER model restoration so the shadow is
    # paired with the exact resumed weights. The state payload carries the EMA
    # tensors; the old unpaired `ema-*.pt` sidecars are no longer consulted.
    ema = EmaWeights(model, profile.ema_decay) if profile.ema_decay > 0 else None
    if ema is not None:
        saved_ema = resumed_shadow_ema
        if isinstance(saved_ema, dict):
            ema.load_state_dict(saved_ema)
            log.info("[EMA] restored paired shadow from run state")
        elif restored is not None:
            log.warning(
                "[EMA] resumed state has no paired EMA payload; "
                "rebuilding the shadow from restored weights"
            )
        # Drop the state payload reference now that it has been copied into
        # the live shadow; otherwise the tensors stay resident all run.
        saved_ema = None
    resumed_shadow_ema = None
    if restored is not None:
        restored.ema_state = None

    # --- reigning champion (regime-level pointer, Â§5.1) ---------------------
    # A resumed run first tries ITS OWN checkpoint for the restored champion
    # tag (exact rebuild), then falls back to the regime pointer.
    champion_model: GambitNet | None = None
    # FB-2: the champion's tag and its checkpoint path are resolved TOGETHER
    # (one checkpoint object) and carried as a pair everywhere, so the
    # champion.json writer can never pair one checkpoint's tag with another's
    # path â€” the observed corruption (`runs/scratch/champion.json` exhibited
    # tag ckpt-001536-0768 with a path pointing at a different file).
    champion_ckpt_path: Path | None = None
    pointer = _load_champion_pointer(champion_file)
    if champion_tag is not None:
        own_checkpoint = paths.checkpoints / f"{champion_tag}.pt"
        loaded: tuple[GambitNet, str, float] | None = None
        loaded_from: Path | None = None
        if own_checkpoint.exists():
            loaded = _load_champion(own_checkpoint, device)
            loaded_from = own_checkpoint
        if loaded is None and pointer is not None:
            loaded = _load_champion(pointer[0], device)
            loaded_from = pointer[0]
            if loaded is not None and pointer[0].stem != champion_tag:
                # Never pair the restored tag with a different checkpoint
                # filename (FB-2); adopt the loaded pointer's identity as one
                # consistent (tag, path, elo, glicko) tuple.
                log.warning(
                    "[CHAMPION] restored tag %s missing; adopting pointer %s",
                    champion_tag,
                    pointer[0].name,
                )
                champion_tag = pointer[0].stem
                champion_elo = pointer[1]
                champion_glicko = (
                    GlickoRating.from_dict(pointer[2])
                    if pointer[2] is not None
                    else None
                )
        if loaded is not None:
            champion_model = loaded[0]
            champion_ckpt_path = loaded_from
            log.info(
                "[CHAMPION] resumed champion %s (elo %.1f)", champion_tag, champion_elo
            )
    elif pointer is not None:
        loaded = _load_champion(pointer[0], device)
        if loaded is not None:
            # FB-2: the pointer's checkpoint filename is the canonical tag. A
            # legacy/copied checkpoint may embed a stale or missing tag, which
            # would wedge the next gate's _save_champion() integrity check.
            champion_model = loaded[0]
            champion_tag = pointer[0].stem
            champion_elo = pointer[1]
            champion_ckpt_path = pointer[0]
            if loaded[1] != champion_tag:
                log.warning(
                    "[CHAMPION] checkpoint %s embeds tag %r; using filename tag %s",
                    pointer[0].name,
                    loaded[1],
                    champion_tag,
                )
            log.info("[CHAMPION] reigning champion %s (elo %.1f)", champion_tag, champion_elo)

    # --- U9: champion Glicko bootstrap (resume-state -> ledger -> pointer) --
    # A state file written before U9 carries no glicko key; the ledger replay
    # reconstructs the champion lineage's record from its recorded gates so a
    # crash-restart across the upgrade keeps a continuous rating series.
    if champion_glicko is None and champion_tag is not None:
        champion_glicko = recompute_glickos(ledger.read()).get(champion_tag)
        if champion_glicko is not None:
            log.info(
                "[GLICKO] champion %s record rebuilt from ledger: r=%.1f rd=%.1f",
                champion_tag,
                champion_glicko.r,
                champion_glicko.rd,
            )
    if champion_glicko is None and pointer is not None and pointer[2] is not None:
        champion_glicko = GlickoRating.from_dict(pointer[2])
    if champion_glicko is None and champion_tag is not None:
        champion_glicko = GlickoRating()
        log.info("[GLICKO] champion %s seeded at the default prior (r=1500, rd=350)", champion_tag)

    summary = RunSummary(
        run_id=resolved_run_id,
        regime=regime.name,
        root=paths.root,
        steps=resumed_steps,
        games_played=resumed_games_played,
        resumed=restored is not None,
    )
    journal_slots = max(
        restored_journal_slots,
        summary.games_played,
        _journal_max_game_slot(journal, resolved_run_id) + 1,
    )
    # Reconcile a gate whose resumable state was saved but whose side effects
    # (ledger/journal/champion pointer/metrics) were interrupted. A marker
    # whose state never advanced is discarded: no side effects were applied
    # before the state save, so the iteration replays safely.
    pending_gate_path = paths.root / GATE_PENDING_FILENAME
    if pending_gate_path.is_file():
        pending_gate: object = None
        try:
            pending_gate = json.loads(pending_gate_path.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            log.warning("[GATE] unreadable pending gate marker %s; discarding", pending_gate_path)
        if isinstance(pending_gate, dict):
            try:
                pending_iter = int(pending_gate.get("iteration", -1))
            except (TypeError, ValueError):
                pending_iter = -1
            if pending_iter >= 0 and pending_iter + 1 <= iteration_start:
                log.info("[GATE] reconciling committed gate for iteration %d", pending_iter)
                _apply_gate_pending(
                    pending_gate,
                    ledger=ledger,
                    metrics=metrics,
                    journal=journal,
                    champion_file=champion_file,
                    device=device,
                )
            else:
                log.warning(
                    "[GATE] discarding uncommitted gate marker for iteration %d (state resumes at %d)",
                    pending_iter,
                    iteration_start,
                )
        elif pending_gate is not None:
            log.warning("[GATE] invalid pending gate marker %s; discarding", pending_gate_path)
        pending_gate_path.unlink(missing_ok=True)
    heartbeat_path = Path(data_dir) / HEARTBEAT_FILENAME
    heartbeat_state: dict[str, object] = {
        "stage": "starting",
        "stage_ts": time.time(),
        "iteration": iteration_start,
        "progress_ts": time.time(),
        "progress_seq": 0,
    }
    heartbeat_lock = threading.Lock()
    heartbeat_stop = threading.Event()

    def mark_progress() -> None:
        """Record real forward progress (called by game streams / spool polls)."""
        with heartbeat_lock:
            heartbeat_state["progress_ts"] = time.time()
            heartbeat_state["progress_seq"] = int(heartbeat_state["progress_seq"]) + 1

    def _beat(
        stage: str,
        *,
        iteration: int = 0,
        progress: bool = True,
        **extra: object,
    ) -> None:
        """Best-effort liveness heartbeat; a full disk must not kill training."""
        try:
            with heartbeat_lock:
                if heartbeat_state.get("stage") != stage:
                    heartbeat_state["stage_ts"] = time.time()
                heartbeat_state["stage"] = stage
                heartbeat_state["iteration"] = iteration
                if stage == "collect" and "wait_timeout_s" in extra:
                    heartbeat_state["collect_timeout_s"] = extra["wait_timeout_s"]
                elif stage != "collect":
                    heartbeat_state.pop("collect_timeout_s", None)
                if progress:
                    heartbeat_state["progress_ts"] = time.time()
                    heartbeat_state["progress_seq"] = (
                        int(heartbeat_state["progress_seq"]) + 1
                    )
                payload_extra = dict(extra)
                if stage == "collect" and "collect_timeout_s" in heartbeat_state:
                    payload_extra.setdefault(
                        "collect_timeout_s", heartbeat_state["collect_timeout_s"]
                    )
                payload_extra["stage_ts"] = heartbeat_state.get(
                    "stage_ts", time.time()
                )
                payload_extra["progress_ts"] = heartbeat_state["progress_ts"]
                payload_extra["progress_seq"] = heartbeat_state["progress_seq"]
                write_heartbeat(
                    heartbeat_path,
                    run_id=resolved_run_id,
                    stage=stage,
                    iteration=iteration,
                    step=summary.steps,
                    games=summary.games_played,
                    extra=payload_extra,
                )
        except Exception:
            log.warning("[HEARTBEAT] could not write %s", heartbeat_path, exc_info=True)

    def _heartbeat_worker() -> None:
        # Stage boundaries alone are not enough: a rust-worker collection can
        # block for spool_timeout_s and a gate can run for tens of minutes.
        # Refresh the timestamp so the watchdog sees a live process while the
        # stage label continues to describe the current phase. Progress is
        # carried separately so a hung main thread cannot look alive forever.
        while not heartbeat_stop.wait(HEARTBEAT_INTERVAL_SECONDS):
            _beat(
                str(heartbeat_state["stage"]),
                iteration=int(heartbeat_state["iteration"]),
                progress=False,
            )

    _beat("starting", iteration=iteration_start)
    last_iteration_lr = -1.0  # WP-A: forces the first iteration's LR log line
    last_loss: float | None = None
    last_policy_loss: float | None = None
    last_value_loss: float | None = None
    last_match: MatchResult | None = None
    last_confirm_match: MatchResult | None = None
    last_opponent_glicko: GlickoRating | None = None
    last_decision: PromotionDecision | None = None
    collect_seconds_total = 0.0
    session_games = 0  # games collected in THIS invocation (resume-aware g/h)

    # FS-6b: game ids are unique across the WHOLE run â€” iteration i owns the
    # slot block [i*N, (i+1)*N), built fresh per loop pass below, so journal
    # events from different iterations (and across a resume) never interleave
    # in one slot on the client's board grid.
    if effective_stream:
        log.info("[STREAM] live move streaming on (journal %s)", journal.path)
    # WP-H H5: "rust_workers" swaps the GAME SOURCE only (a spool of
    # worker-produced JSONL games); buffer/training/gates/journal are
    # backend-agnostic. With the default "python" nothing below changes.
    if profile.use_fastpath:
        from .fastpath import enable_fastpath

        enable_fastpath()
    else:
        # The fastpath is process-global: a previous run in this process
        # must not leak Rust semantics into a Python-requested profile.
        from .fastpath import disable_fastpath

        disable_fastpath()
    rust_backend = profile.selfplay_backend == "rust_workers"
    onnx_dir = paths.root / "onnx"
    spool_dir = Path(profile.spool_dir) if profile.spool_dir else paths.root / "spool"
    # TRN-005: claims are acknowledged only after a run state containing them
    # is durable. Recover any in-flight claims from a previous process now.
    pending_claims: list[str] = []
    pending_claim_starts: dict[str, int] = {}
    carry_claims: list[str] = []
    carry_claim_distances: dict[str, int] = {}
    total_buffer_examples = len(buffer)
    committed_claims = resumed_spool_claims
    if not isinstance(committed_claims, (list, tuple)):
        committed_claims = []
    committed_claim_names = [str(name) for name in committed_claims]
    resumed_spool_claims = None
    # Always reconcile claims against the persisted state/spool, independent of
    # the CURRENT backend: resuming a rust_workers lineage under python must
    # still commit/requeue its claimed files before the next state save.
    if rust_backend or committed_claim_names or (spool_dir / "inbox").is_dir():
        _requeued, _moved, failed_committed = recover_spool_claims_status(
            spool_dir, committed_claim_names
        )
        # Committed claims whose move to processed/ failed remain in claimed/;
        # keep carrying them in future states until acknowledgement succeeds.
        carry_claims = list(dict.fromkeys(failed_committed))
        for claim in carry_claims:
            known_distance = resumed_spool_claim_distances.get(claim)
            carry_claim_distances[claim] = (
                int(known_distance)
                if known_distance is not None
                else _UNKNOWN_CLAIM_DISTANCE
            )
        if restored_buffer_omitted and _requeued:
            # The restored state had no replay buffer, so its uncommitted
            # claims were requeued for re-collection. They were already
            # counted in games_played (and archived) before the buffer-less
            # save; subtract them now so re-collection restores the same
            # count/archive offsets instead of double-counting.
            accounted = _requeued
            if resumed_requeued_claims is not None:
                accounted = min(accounted, len(set(resumed_requeued_claims)))
            if accounted > 0:
                summary.games_played = max(0, summary.games_played - accounted)
                log.info(
                    "[RESUME] reconciled %d requeued claimed game(s) from "
                    "buffer-omitted state",
                    accounted,
                )

    def _spool_claim_state_for_save() -> tuple[list[str], dict[str, int]]:
        missing = [claim for claim in pending_claims if claim not in pending_claim_starts]
        if missing:
            log.error(
                "[RUST-SPOOL] missing buffer position for %d pending claim(s)",
                len(missing),
            )
        claims = [*pending_claims, *carry_claims]
        distances: dict[str, int] = {}
        for claim in pending_claims:
            start = pending_claim_starts.get(claim)
            # Missing position => conservative huge distance (withhold).
            distances[claim] = (
                total_buffer_examples - start
                if start is not None
                else _UNKNOWN_CLAIM_DISTANCE
            )
        for claim in carry_claims:
            if claim in distances:
                continue
            # Carry claims track their own distance from the buffer end;
            # unknown positions are withheld conservatively rather than
            # passed through the persisted-window check with distance 0.
            distances[claim] = carry_claim_distances.get(
                claim, _UNKNOWN_CLAIM_DISTANCE
            )
        return claims, distances

    def _handle_claim_commit(
        persisted_claims_out: list[list[str]],
        buffer_omitted: bool,
        *,
        context: str,
    ) -> None:
        nonlocal pending_claims, pending_claim_starts, carry_claims, carry_claim_distances
        if buffer_omitted:
            log.warning(
                "[RUST-SPOOL] %s state saved without replay buffer; "
                "withholding %d claim(s) for retry",
                context,
                len(pending_claims) + len(carry_claims),
            )
            return
        committed = (
            persisted_claims_out[0]
            if persisted_claims_out
            else [*pending_claims, *carry_claims]
        )
        committed_set = set(committed)
        withheld = [claim for claim in pending_claims if claim not in committed_set]
        if withheld:
            log.warning(
                "[RUST-SPOOL] %d claim(s) fell outside the persisted buffer window; "
                "leaving them in claimed/ for recovery",
                len(withheld),
            )
        _moved, failed_claims = ack_spool_claims_status(spool_dir, committed)
        if failed_claims:
            log.error(
                "[RUST-SPOOL] %d claim(s) not acknowledged; retrying next save",
                len(failed_claims),
            )
            failed_set = set(failed_claims)
            pending_claims = [claim for claim in pending_claims if claim in failed_set]
            pending_claim_starts = {
                name: start
                for name, start in pending_claim_starts.items()
                if name in failed_set
            }
            carry_claims = [claim for claim in carry_claims if claim in failed_set]
            carry_claim_distances = {
                name: distance
                for name, distance in carry_claim_distances.items()
                if name in failed_set
            }
        else:
            pending_claims.clear()
            pending_claim_starts.clear()
            carry_claims.clear()
            carry_claim_distances.clear()
    current_weight_version = -1  # last exported worker model version
    version_stride = max(profile.train_steps, 1)  # one iteration's version stride
    if rust_backend:
        # Resume must restore the staleness horizon too: otherwise the first
        # post-resume drain accepts arbitrarily old spool games. A fresh run
        # has no pointer yet, which means "no horizon" rather than a crash.
        # An existing pointer is trusted only when its version matches the
        # restored state and its referenced model exists, is readable, and
        # hashes to the recorded sha256; otherwise publish the restored model.
        expected_version = max(summary.steps, 0)
        pointer: ModelPointer | None = None
        try:
            pointer = read_model_pointer(onnx_dir)
        except (ModelPointerError, OSError) as exc:
            log.warning("[RUST-EXPORT] unusable model pointer (%s); re-exporting", exc)
        if pointer is not None and _worker_pointer_is_usable(pointer, expected_version):
            current_weight_version = pointer.weight_version
        else:
            if pointer is not None:
                log.warning(
                    "[RUST-EXPORT] existing pointer v%d cannot be trusted for restored "
                    "state v%d; re-exporting restored model",
                    pointer.weight_version,
                    expected_version,
                )
            # Fresh/invalid pointer: workers wait for latest.json and the
            # trainer waits for the spool, so publish the model BEFORE entering
            # the collect loop. Export failure is fatal (non-zero exit) rather
            # than leaving workers deadlocked forever.
            try:
                pointer = export_model_to_onnx(
                    model,
                    onnx_dir,
                    weight_version=expected_version,
                )
            except Exception:
                log.exception(
                    "[RUST-EXPORT] initial export v%d failed; aborting before collect",
                    expected_version,
                )
                raise
            current_weight_version = pointer.weight_version
            prune_exported_models(onnx_dir)
            log.info(
                "[RUST-EXPORT] initial v%d -> %s",
                pointer.weight_version,
                pointer.path.name,
            )
        log.info("[SELFPLAY] backend=rust_workers: spool=%s models=%s", spool_dir, onnx_dir)
    queued_evaluator: QueuedNNEvaluator | None = None
    provider = build_data_provider(regime)
    heartbeat_thread: threading.Thread | None = None
    try:
        heartbeat_thread = threading.Thread(
            target=_heartbeat_worker, name="trainer-heartbeat", daemon=True
        )
        heartbeat_thread.start()
        if profile.eval_every > 0 and not eval_set_file.is_file():
            try:
                _bootstrap_eval_set(
                    eval_set_file,
                    buffer,
                    profile,
                    iteration=iteration_start,
                    run_id=resolved_run_id,
                    source="replay_buffer",
                )
            except Exception:
                log.exception(
                    "[EVAL] could not bootstrap frozen eval set at startup; "
                    "will retry at the eval cadence"
                )
        if rust_backend:
            pass  # collection needs no in-process NN evaluator (workers run ort)
        elif effective_parallel > 1:
            queued_evaluator = QueuedNNEvaluator(model, device)
            log.info("[SELFPLAY] parallel_games=%d via the queued evaluator", effective_parallel)

        # Phase C: the optimize step runs through the engine Learner boundary
        # (TorchLearner) â€” proven bit-exact against the former inline math by
        # tests/test_torch_learner.py. Loss values, gradients, grad-clip,
        # optimizer steps, and EMA updates are behavior-identical.
        learner = TorchLearner(
            model,
            optimizer,
            value_head=profile.model.value_head,
            grad_clip=profile.grad_clip,
            ema=ema,
            device=device,
        )

        iteration = iteration_start
        # Valid fresh games already collected for the current iteration across
        # starved rust-spool retries (persisted on starved saves, reset after
        # each completed iteration).
        iteration_games = restored_iteration_games
        iteration_collect_seconds = restored_iteration_collect_seconds
        while iteration < profile.iterations:
            # --- collect (provider-driven, Â§5.2) ----------------------------
            _beat(
                "collect",
                iteration=iteration,
                progress=False,
                wait_timeout_s=profile.spool_timeout_s,
            )
            model.eval()
            if rust_backend:
                # WP-H H4: games come from external rust worker processes;
                # collection itself needs no in-process NN evaluator.
                evaluator = None
            elif queued_evaluator is not None:
                evaluator: Evaluator = queued_evaluator
            else:
                evaluator = BatchNNEvaluator(model, device)
            selfplay_config = SelfPlayConfig(
                search=SearchConfig(
                    num_simulations=profile.sims,
                    search_kind=regime.search_kind,
                    gumbel_candidates=regime.gumbel_candidates,
                    search_backend=profile.search_backend,
                    root_noise=regime.search_kind != "gumbel",
                ),
                max_plies=profile.max_plies,
                temperature_plies=min(profile.temperature_plies, profile.max_plies),
                censored_value_policy=profile.censored_value_policy,
                playout_randomization=regime.playout_randomization,
                playout_cap_full_prob=regime.playout_cap_full_prob,
                playout_cap_fast_fraction=regime.playout_cap_fast_fraction,
                playout_cap_start_ply=regime.playout_cap_start_ply,
                # WP-D: recorded example planes match the model's encoder â€”
                # 104-plane v2 models train on move-stack-history encodings.
                encoder_version=encoder_version,
            )
            elapsed_minutes = _elapsed_minutes_now()
            elapsed_before_collect = elapsed_minutes
            progress = (iteration + 1) / max(profile.iterations, 1)
            collect_started = time.monotonic()
            stream_context = StreamContext(
                journal=journal,
                run_id=resolved_run_id,
                regime=regime.name,
                enabled=effective_stream,
                # Monotonic slot cursor persisted in the run state and advanced
                # by planned attempts (including failed parallel games), so
                # journal slot ids are never reused within a run.
                game_offset=journal_slots,
                on_progress=mark_progress,
            )
            games_this_iter: list[SelfPlayResult]
            game_claim_names: list[str | None] = []
            starved = False
            if rust_backend:
                # WP-H H4: block for worker games (up to spool_timeout_s);
                # a shortfall proceeds with fewer games - the min_examples
                # guard below skips training until the buffer is viable.
                # Freshness: newest games claimed first and nothing older than
                # 3 ITERATIONS is ever read (A86); stale files are only
                # deleted under disk pressure (purge_stale_games).
                staleness_horizon = (
                    max(current_weight_version - 3 * version_stride, 0)
                    if current_weight_version >= 0
                    else None
                )
                if staleness_horizon is not None:
                    purge_stale_games(spool_dir, staleness_horizon)
                # Retention: at GPU-speed self-play the claimed archive grows
                # ~60 GB/day; keep a 20k-game / 48h window instead.
                prune_processed_games(spool_dir)
                # Racing guard: an iteration that finds almost no fresh games
                # must NOT train - it would burn 288 steps on stale replay and
                # export a version the fleet has not even played yet. But the
                # wait is bounded by HALF a batch, not a full one: `want` is the
                # minimum, so a fast fleet is never held back for 10 minutes
                # waiting to top up to `games_per_iteration` (collect blocks
                # until `want` is reached or its timeout expires).
                min_fresh = max(profile.games_per_iteration // 2, 1)
                # Count fresh games collected across starved retries: a degraded
                # fleet that yields fewer than min_fresh per timeout still makes
                # forward progress instead of looping forever on the same target.
                needed_for_min = max(min_fresh - iteration_games, 0)
                spool_records: list[dict[str, object]] = []
                if needed_for_min > 0:
                    spool_records = collect_from_spool(
                        spool_dir,
                        needed_for_min,
                        timeout_s=profile.spool_timeout_s,
                        poll_s=1.0,
                        min_weight_version=staleness_horizon,
                        on_claim=mark_progress,
                    )
                projected = iteration_games + len(spool_records)
                # Top up with whatever else is already waiting - never wait for
                # it (a short non-blocking-ish poll keeps iterations tight).
                if needed_for_min == 0 or projected >= min_fresh:
                    extra_want = max(profile.games_per_iteration - projected, 0)
                    if extra_want > 0:
                        spool_records.extend(
                            collect_from_spool(
                                spool_dir,
                                extra_want,
                                timeout_s=min(5.0, profile.spool_timeout_s),
                                poll_s=0.5,
                                min_weight_version=staleness_horizon,
                                on_claim=mark_progress,
                            )
                        )
                versions = sorted({r["weight_version"] for r in spool_records})
                if versions and versions != [current_weight_version]:
                    log.info(
                        "[RUST-SPOOL] games tagged weight_version %s (trainer at v%d)",
                        versions,
                        current_weight_version,
                    )
                games_this_iter = []
                bad_records = []
                for record in spool_records:
                    try:
                        result = record_to_selfplay_result(record, tb=tb_corrector)
                    except Exception:
                        # One poison record must not abort the whole batch
                        # after every claim was already moved. Quarantine it
                        # and keep the valid neighbors.
                        log.exception(
                            "[RUST-SPOOL] could not convert claimed game %s",
                            record.get("worker_id", "?"),
                        )
                        bad_records.append(record)
                        continue
                    games_this_iter.append(result)
                    # Claims stay in claimed/ until the run state containing
                    # this game's rows is durable (see save_run_state below).
                    claim = record.get(CLAIM_KEY)
                    if isinstance(claim, str):
                        pending_claims.append(claim)
                        game_claim_names.append(claim)
                    else:
                        game_claim_names.append(None)
                if bad_records:
                    bad_names = claim_names(bad_records)
                    _rejected, failed_rejects = reject_spool_claims_status(
                        spool_dir, bad_names
                    )
                    if failed_rejects:
                        log.error(
                            "[RUST-SPOOL] %d poison claim(s) not quarantined; "
                            "left in claimed/ for recovery",
                            len(failed_rejects),
                        )
                previous_games = iteration_games
                iteration_games += len(games_this_iter)
                if iteration_games < min_fresh:
                    starved = True
                    log.warning(
                        "[RUST-SPOOL] starved: only %d/%d fresh games for iteration "
                        "(+%d earlier, +%d now; trainer v%d) - keeping claimed games "
                        "and retrying collection without optimizing/exporting",
                        iteration_games,
                        profile.games_per_iteration,
                        previous_games,
                        len(games_this_iter),
                        current_weight_version,
                    )
            else:
                games_this_iter = provider.collect(
                    evaluator,
                    profile.games_per_iteration,
                    selfplay_config,
                    parallel_games=effective_parallel,
                    elapsed_minutes=elapsed_minutes,
                    progress=progress,
                    rng=play_rng,  # FS-5: the run's play stream, restored on resume
                    stream=stream_context,  # FS-6b: live per-move journal events
                )
                if profile.games_per_iteration > 0 and not games_this_iter:
                    raise RuntimeError(
                        f"data provider {provider.__class__.__name__} collected zero games "
                        f"for iteration {iteration}; refusing to advance with no data"
                    )
                journal_slots += profile.games_per_iteration
                game_claim_names = [None] * len(games_this_iter)
            collect_seconds = time.monotonic() - collect_started
            collect_seconds_total += collect_seconds
            iteration_collect_seconds += collect_seconds
            if not rust_backend:
                iteration_games += len(games_this_iter)
            # Refresh wall-clock elapsed AFTER collection so a long spool wait
            # or starved retry is persisted (hybrid phase + ladder clocks).
            elapsed_minutes = _elapsed_minutes_now()
            _archive_selfplay_games(
                profile,
                data_dir=data_dir,
                run_id=resolved_run_id,
                games=games_this_iter,
                game_offset=summary.games_played,
            )
            for result, game_claim in zip(games_this_iter, game_claim_names):
                claim_start = total_buffer_examples
                buffer.add(
                    {
                        "board_tensor": ex.planes,
                        "policy": ex.policy,
                        "value": ex.value,
                        "policy_mask": getattr(ex, "policy_mask", 1.0),
                    }
                    for ex in result.examples
                )
                added_examples = len(result.examples)
                total_buffer_examples += added_examples
                for carry_name in list(carry_claim_distances):
                    existing_distance = carry_claim_distances[carry_name]
                    if existing_distance < _UNKNOWN_CLAIM_DISTANCE:
                        carry_claim_distances[carry_name] = (
                            existing_distance + added_examples
                        )
                if game_claim is not None:
                    pending_claim_starts[game_claim] = claim_start
                summary.games_played += 1
                session_games += 1
            games_per_hour_measured = (
                iteration_games / iteration_collect_seconds * 3600.0
                if iteration_collect_seconds > 0
                else None
            )
            log.info(
                "[SELFPLAY] iter %d: %d games via %s, buffer=%d, results=%s",
                iteration,
                iteration_games,
                provider.__class__.__name__,
                len(buffer),
                [r.result for r in games_this_iter],
            )
            if starved:
                # Never optimize/export a new weight version the fleet has not
                # played: persist any claimed games already added, then retry
                # the same iteration without advancing the iteration counter.
                if (
                    games_this_iter
                    or pending_claims
                    or carry_claims
                    or collect_seconds > 0.0
                    or elapsed_minutes > elapsed_before_collect
                ):
                    elapsed_minutes = _elapsed_minutes_now()
                    buffer_omitted: list[bool] = []
                    persisted_claims_out: list[list[str]] = []
                    spool_claims_for_save, claim_distances = _spool_claim_state_for_save()
                    save_run_state(
                        paths,
                        iterations_completed=iteration,
                        model=model,
                        optimizer=optimizer,
                        buffer=buffer,
                        play_rng=play_rng,
                        steps=summary.steps,
                        games_played=summary.games_played,
                        champion_tag=champion_tag,
                        champion_elo=champion_elo,
                        profile=profile,
                        champion_glicko=(
                            champion_glicko.to_dict() if champion_glicko is not None else None
                        ),
                        ema_state=ema.state_dict() if ema is not None else None,
                        spool_claims=spool_claims_for_save,
                        replay_rng_state=(
                            buffer.rng_state() if replay_backend == "engine" else None
                        ),
                        replay_backend=replay_backend,
                        arena_games_total=arena_games_total,
                        last_snapshot_minute=last_snapshot_minute,
                        elapsed_minutes=elapsed_minutes,
                        journal_slots=journal_slots,
                        regime=regime,
                        buffer_omitted_out=buffer_omitted,
                        spool_claim_distances_from_end=claim_distances,
                        committed_claims_out=persisted_claims_out,
                        iteration_games=iteration_games,
                        iteration_collect_seconds=iteration_collect_seconds,
                    )
                    _handle_claim_commit(
                        persisted_claims_out,
                        bool(buffer_omitted and buffer_omitted[0]),
                        context="starved",
                    )
                _beat("collect", iteration=iteration, shortfall=True, progress=False)
                continue
            _beat("train", iteration=iteration, collected=len(games_this_iter))

            # --- optimize ---------------------------------------------------
            # WP-A: per-iteration LR (constant when no schedule is configured).
            iteration_lr = _iteration_lr(
                profile, summary.steps, iteration, regime.learning_rate, profile.iterations
            )
            for group in optimizer.param_groups:
                group["lr"] = iteration_lr
            if iteration_lr != last_iteration_lr:
                log.info(
                    "[TRAIN] iteration %d: lr %.4g%s",
                    iteration,
                    iteration_lr,
                    " (schedule rung)" if profile.lr_schedule is not None else "",
                )
                last_iteration_lr = iteration_lr
            model.train()
            sample_with_indices = getattr(buffer, "sample_with_indices", None)
            for _step in range(profile.train_steps):
                if sample_with_indices is not None:
                    batch = sample_with_indices(profile.batch_size)
                else:
                    batch = buffer.sample(profile.batch_size)
                if batch is None or len(batch[0]) < profile.min_examples:
                    log.info("[TRAIN] buffer too small (%s), skipping step", len(buffer))
                    break
                # Phase C: the optimize step lives behind the engine Learner
                # boundary (bit-exact with the former inline math â€” see
                # tests/test_torch_learner.py). Device movement, WP2 masking,
                # TRN-001 W/D/L targets, grad-clip, and EMA are all inside.
                # NOTE: named step_metrics â€” `metrics` is the MetricsWriter
                # instance for data/metrics.json; shadowing it here would make
                # the per-iteration dashboard writes hit a throwaway dict.
                if len(batch) == 5:
                    states, policies, values, masks, indices = batch
                    step_batch = replay_batch_from_legacy(
                        states, policies, values, masks, indices=indices
                    )
                else:
                    step_batch = replay_batch_from_legacy(*batch)
                step_metrics = learner.train_step(step_batch)
                summary.steps += 1
                mark_progress()
                last_loss = step_metrics["loss"]
                last_policy_loss = step_metrics["policy_loss"]
                last_value_loss = step_metrics["value_loss"]
            if last_loss is not None:
                summary.final_loss = last_loss
                log.info("[TRAIN] iter %d: loss %.4f", iteration, last_loss)
            _beat("eval", iteration=iteration)

            # WP5: training-health metrics on a fresh sampled batch:
            # policy CE, policy entropy, P UL (CE vs uniform) and value
            # accuracy. Cheap (one forward, no grads) and journaled so
            # value-head overfitting / entropy collapse are visible early.
            # NOTE: this batch is drawn from the LIVE buffer, so the number is
            # not comparable across iterations (that is why it swings 0.8-3.7).
            # The FROZEN eval-set scores below are the comparable series.
            health: dict[str, object] | None = None
            holdout = buffer.sample(256)
            if holdout is not None and len(holdout[0]) >= 4:
                h_t, h_p, h_v, h_m = holdout
                model.eval()
                with torch.no_grad():
                    out_p, out_v = model(h_t.to(device))
                    lp = torch.log_softmax(out_p, dim=-1)
                    ce_rows = -(h_p.to(device) * lp).sum(dim=-1)
                    mask = h_m.to(device)
                    policy_ce = float((ce_rows * mask).sum() / mask.sum().clamp(min=1.0))
                    probs = lp.exp()
                    entropy = float(-(probs * lp).sum(dim=-1).mean())
                    p_ul = float(-lp.mean())
                    if profile.model.value_head == "wdl":
                        # wdl_targets returns one class index per row. The old
                        # argmax(dim=-1) collapsed the whole batch to a scalar,
                        # so value_acc compared every prediction to one class.
                        tgt = wdl_targets(h_v.to(device))
                        value_acc = float((out_v.argmax(dim=-1) == tgt).float().mean())
                    else:
                        value_acc = None  # scalar head: no WDL accuracy
                model.train()
                health = {
                    "policy_ce": policy_ce,
                    "policy_entropy": entropy,
                    "p_ul": p_ul,
                    "value_acc": value_acc,
                }
                journal.append(
                    {
                        "kind": "metrics",
                        "iteration": iteration,
                        "regime": regime.name,
                        "run_id": resolved_run_id,
                        **health,
                    }
                )
                log.info(
                    "[METRICS] iter %d: policy_ce %.3f entropy %.2f p_ul %.3f value_acc %.2f",
                    iteration, policy_ce, entropy, p_ul, value_acc,
                )

            # Frozen eval-set scores: the COMPARABLE progress series. Built once
            # (training/eval_set.py) and scored against identical positions every
            # eval_every iterations, with proper scoring rules instead of argmax
            # accuracy (research A88).
            if profile.eval_every > 0 and (iteration + 1) % profile.eval_every == 0:
                try:
                    evalset_path = resolve_eval_set_path(profile.eval_set_path, paths.root)
                    if not evalset_path.is_file():
                        _bootstrap_eval_set(
                            evalset_path,
                            buffer,
                            profile,
                            iteration=iteration,
                            run_id=resolved_run_id,
                            source="replay_buffer",
                        )
                    if evalset_path.is_file():
                        eval_data = load_cached_eval_set(evalset_path, _eval_cache)
                        scores = score(
                            model,
                            eval_data,
                            device,
                            value_head=profile.model.value_head,
                        )
                        manifest = load_eval_set_manifest(evalset_path)
                        journal.append(
                            {
                                "kind": "eval",
                                "iteration": iteration,
                                "regime": regime.name,
                                "run_id": resolved_run_id,
                                "eval_set_path": str(evalset_path),
                                "eval_set_sha256": (
                                    manifest.get("sha256")
                                    if isinstance(manifest, dict)
                                    else None
                                ),
                                **scores,
                            }
                        )
                        log.info(
                            "[EVAL] iter %d: policy_ce %.3f top1 %.3f value_ce %.3f "
                            "brier %.3f mean_p_true %.3f score_mae %.3f (n=%d)",
                            iteration,
                            scores["eval_policy_ce"],
                            scores["eval_policy_top1"],
                            scores["eval_value_ce"],
                            scores["eval_value_brier"],
                            scores["eval_mean_p_true"],
                            scores["eval_score_mae"],
                            int(scores["eval_n"]),
                        )
                    elif iteration == 0:
                        log.info(
                            "[EVAL] no frozen eval set at %s; build one with "
                            "`python -m training.eval_set build`",
                            evalset_path,
                        )
                except Exception:
                    log.exception("[EVAL] scoring failed; continuing without it")

            # WP4: build the EMA eval copy lazily. Only iterations that
            # actually export, checkpoint, or gate need it; a full
            # deepcopy + shadow apply on every other iteration is waste.
            # Loop-varying values are bound as defaults so the helpers are
            # not late-binding closures (B023).
            eval_holder: dict[str, object] = {"built": False, "model": None}

            def resolve_eval_model(
                holder: dict[str, object] = eval_holder,
                base_model: torch.nn.Module = model,
                ema_weights: object = ema,
                ready: bool = ema is not None
                and iteration >= profile.ema_min_iteration,
            ) -> torch.nn.Module | None:
                if not holder["built"]:
                    holder["built"] = True
                    if ready and ema_weights is not None:
                        candidate = copy.deepcopy(base_model)
                        ema_weights.apply_to(candidate)
                        candidate.eval()
                        holder["model"] = candidate
                return holder["model"]  # type: ignore[return-value]

            def export_weights(
                resolve: object = resolve_eval_model,
                base_model: torch.nn.Module = model,
            ) -> torch.nn.Module:
                resolved = resolve()
                return base_model if resolved is None else resolved

            if rust_backend:
                # WP-H H4: publish the current weights to the worker fleet
                # every iteration (atomic ONNX file + latest.json pointer;
                # workers hot-reload BETWEEN games only). Failures log and
                # never kill the run - workers keep the last good model.
                try:
                    prev_weight_version = current_weight_version
                    pointer = export_model_to_onnx(
                        export_weights(),
                        onnx_dir,
                        weight_version=max(summary.steps, current_weight_version + 1),
                    )
                    current_weight_version = pointer.weight_version
                    # Keep the export directory bounded (one file per iteration,
                    # never pruned: 944 files / 14.6 GB by 2026-11-28).
                    prune_exported_models(onnx_dir)
                    # One iteration's version stride (weight_version follows
                    # cumulative steps, so the stride is ~train_steps). The
                    # staleness horizon is expressed in ITERATIONS, not raw
                    # version units.
                    if prev_weight_version >= 0:
                        version_stride = max(current_weight_version - prev_weight_version, 1)
                    else:
                        version_stride = max(profile.train_steps, 1)
                    log.info(
                        "[RUST-EXPORT] v%d -> %s (%.1f MB)",
                        pointer.weight_version,
                        pointer.path.name,
                        pointer.path.stat().st_size / 1e6,
                    )
                except Exception as exc:  # noqa: BLE001 - export must not kill training
                    log.error("[RUST-EXPORT] iteration %d export failed: %s", iteration, exc)

            # --- FS-6 journal: one event per iteration ----------------------
            journal.append(
                {
                    "kind": "iteration",
                    "iteration": iteration,
                    "loss": last_loss,
                    "policy_loss": last_policy_loss,
                    "value_loss": last_value_loss,
                    "elo": champion_elo,
                    "arena_result": None,
                    "games": iteration_games,
                    "buffer_size": len(buffer),
                    "games_per_hour": round(games_per_hour_measured, 1)
                    if games_per_hour_measured is not None
                    else None,
                    "parallel_games": effective_parallel,
                    "lr": iteration_lr,
                    "encoder_version": encoder_version,
                    "regime": regime.name,
                    "run_id": resolved_run_id,
                }
            )

            # --- ladder + arena gate (Â§5.1) ---------------------------------
            model.eval()
            # Dashboard freshness: metrics.json used to be written ONLY inside
            # the gate branch, so between gates the site showed Elo/games from
            # days earlier (994 games while the run was at 31k). update() merges,
            # so this per-iteration write is cheap and non-destructive.
            metrics.update(
                elo=champion_elo,
                games_played=summary.games_played + arena_games_total,
                loss=summary.final_loss,
                champion=champion_tag,
                regime=regime.name,
                run_id=resolved_run_id,
                source="trainer",
                elo_estimator="per-game-v1",
                parallel_games=effective_parallel,
            )
            elapsed_minutes = _elapsed_minutes_now()
            # Gate cadence is measured in ITERATIONS, not process-uptime: the
            # wall-clock marker restarts at 0 on every resume, and with the
            # watchdog/restart cadence the 180-minute marker was unreachable, so
            # the ladder silently never ran (arena.jsonl frozen for days while
            # the trainer advanced 30k games). Iteration numbers are persisted,
            # so this survives restarts.
            due_markers = due_snapshot_minutes(
                profile.ladder, elapsed_minutes, last_snapshot_minute
            )
            iteration_gate_due = (
                profile.gate_every_iterations > 0
                and (iteration + 1) % profile.gate_every_iterations == 0
            )
            # `due` is a flag; keep the marker list separate. Assigning a
            # bool here crashed the gate path at `max([elapsed, *due])`
            # (TypeError) before the checkpoint/gate - and because resume
            # replays the same iteration, the run could never advance past
            # the first cadence gate (NIGHT_V2 uses gate_every_iterations=20).
            due = bool(due_markers) or iteration_gate_due
            final_iteration = iteration == profile.iterations - 1
            if not due and not final_iteration and not profile.snapshot_every_iteration:
                # Durability checkpoint: no gate, no ledger entry - just the
                # weights + resumable state, so a crash costs at most N
                # iterations instead of a whole snapshot interval.
                every = profile.checkpoint_every_iterations
                if every > 0 and (iteration + 1) % every == 0:
                    tag = _unique_checkpoint_tag(
                        paths.checkpoints,
                        f"ckpt-{summary.steps:06d}-{summary.games_played:04d}",
                        iteration,
                        summary.checkpoints,
                    )
                    ckpt_path = paths.checkpoints / f"{tag}.pt"
                    _save_checkpoint(
                        export_weights(),
                        ckpt_path,
                        tag,
                        regime.name,
                        resolved_run_id,
                        summary.steps,
                        summary.games_played,
                    )
                    summary.checkpoints.append(tag)
                    elapsed_minutes = _elapsed_minutes_now()
                    buffer_omitted: list[bool] = []
                    persisted_claims_out: list[list[str]] = []
                    spool_claims_for_save, claim_distances = _spool_claim_state_for_save()
                    save_run_state(
                        paths,
                        iterations_completed=iteration + 1,
                        model=model,
                        optimizer=optimizer,
                        buffer=buffer,
                        play_rng=play_rng,
                        steps=summary.steps,
                        games_played=summary.games_played,
                        champion_tag=champion_tag,
                        champion_elo=champion_elo,
                        profile=profile,
                        champion_glicko=(
                            champion_glicko.to_dict() if champion_glicko is not None else None
                        ),
                        ema_state=ema.state_dict() if ema is not None else None,
                        spool_claims=spool_claims_for_save,
                        replay_rng_state=(
                            buffer.rng_state() if replay_backend == "engine" else None
                        ),
                        replay_backend=replay_backend,
                        arena_games_total=arena_games_total,
                        last_snapshot_minute=last_snapshot_minute,
                        elapsed_minutes=elapsed_minutes,
                        journal_slots=journal_slots,
                        regime=regime,
                        buffer_omitted_out=buffer_omitted,
                        spool_claim_distances_from_end=claim_distances,
                        committed_claims_out=persisted_claims_out,
                    )
                    _handle_claim_commit(
                        persisted_claims_out,
                        bool(buffer_omitted and buffer_omitted[0]),
                        context="checkpoint",
                    )
                    log.info(
                        "[CKPT] durability checkpoint %s (every %d iterations)",
                        tag,
                        every,
                    )
                iteration += 1
                iteration_games = 0
                iteration_collect_seconds = 0.0
                continue
            tag = _unique_checkpoint_tag(
                paths.checkpoints,
                f"ckpt-{summary.steps:06d}-{summary.games_played:04d}",
                iteration,
                summary.checkpoints,
            )
            ckpt_path = paths.checkpoints / f"{tag}.pt"
            _save_checkpoint(
                export_weights(),
                ckpt_path, tag, regime.name, resolved_run_id, summary.steps, summary.games_played,
            )
            summary.checkpoints.append(tag)

            # F-5 (audit): each checkpoint is a FRESH candidate with no rating
            # history. base_elo is only the provisional rating inside the Elo
            # expectation term; a candidate that does not promote gets NO rating
            # claim in the ledger (elo=None), and a promoted candidate INHERITS
            # the champion lineage's post-match rating instead of resetting the
            # run's rating to a one-match read from base. champion_elo -- seeded
            # from the reigning pointer / resume state, moved by the match delta
            # at every gate -- is the continuous, honest rating series the
            # journal and metrics feed expose.
            provisional_elo = profile.ladder.base_elo
            # Bound for the HF-publish metadata below; the baseline branch and
            # the promote branch set it to True (both seat a new champion).
            promote = False
            opponent_for_event = champion_tag or "unknown"
            if champion_model is None:
                # First checkpoint becomes champion by default; recorded as baseline.
                first_glicko = champion_glicko or GlickoRating()
                gate_ledger_entry = LedgerEntry(
                    run_id=resolved_run_id,
                    regime=regime.name,
                    checkpoint=tag,
                    opponent="none",
                    games=0,
                    wins=0,
                    draws=0,
                    elo=provisional_elo,
                    glicko_r=first_glicko.r,
                    glicko_rd=first_glicko.rd,
                    kind="baseline",
                    promoted=True,
                )
                # F-1 (audit): the champion is a FROZEN snapshot reloaded from
                # the just-saved checkpoint. Aliasing the live model made every
                # later gate play the model against itself (0.5 forever).
                champion_model = _champion_snapshot(ckpt_path, device, model)
                champion_tag, champion_elo = tag, provisional_elo
                champion_ckpt_path = ckpt_path  # FB-2: tag/path as one pair
                champion_glicko = first_glicko
                promote = True
                log.info("[GATE] %s becomes the first champion (baseline elo %.1f)", tag, provisional_elo)
                last_match = None
                last_confirm_match = None
                last_opponent_glicko = None
                last_decision = None
                opponent_for_event = "none"
            else:
                # U9: LadderConfig is the single source of truth for the SPRT
                # knobs; they are copied onto the match config so `Arena.match`
                # can stop sequentially (gate economics â€” decisive matches
                # cost fewer games; at 16-game gates this is a provable no-op).
                # FB-1: every gate event seeds a FRESH opening set from
                # f(run_seed, gate_index) â€” gate_index is the ABSOLUTE
                # iteration number, so a resumed run reproduces the opening
                # set of the gate it stopped at. Openings are mirrored across
                # color pairs and logged in the gate record below.
                gate_seed = gate_opening_seed(profile.seed, iteration)
                arena_config = replace(
                    profile.ladder.arena,
                    # SPRT early stop forces SEQUENTIAL play (match() switches
                    # to the sequential path whenever it is enabled), which made
                    # every gate 16 x ~8 min = ~2 h and starved training for
                    # half of each 90-min cycle. It is a provable no-op at the
                    # default 16-game size anyway, so it now follows the profile
                    # (night-v2: False -> the 8-way parallel path).
                    sprt_early_stop=profile.ladder.arena.sprt_early_stop,
                    sprt_elo0=profile.ladder.sprt_elo0,
                    sprt_elo1=profile.ladder.sprt_elo1,
                    sprt_alpha=profile.ladder.sprt_alpha,
                    sprt_beta=profile.ladder.sprt_beta,
                    opening_seed=gate_seed,
                )
                if profile.ladder.screen_games > 0:
                    arena_config = replace(arena_config, games=profile.ladder.screen_games)

                def _gate_progress(
                    done: int, total: int, _iteration: int = iteration
                ) -> None:
                    _beat(
                        "gate",
                        iteration=_iteration,
                        gate_games=done,
                        gate_total=total,
                    )

                _beat("gate", iteration=iteration)
                match: MatchResult = _arena_match(
                    export_weights(),
                    champion_model, device, arena_config, tag, champion_tag or "unknown",
                    on_progress=_gate_progress,
                    on_game=lambda record, _iteration=iteration, _tag=tag, _champion=champion_tag: _archive_gate_game(
                        profile,
                        data_dir=data_dir,
                        run_id=resolved_run_id,
                        iteration=_iteration,
                        record=record,
                        candidate_tag=_tag,
                        champion_tag=_champion or "unknown",
                        stage="screen",
                    ),
                )
                # WP6 stage 2: confirmation on FRESH openings (a different
                # seed namespace) once the screen clears its threshold.
                confirm_match = None
                if (
                    profile.ladder.confirm_games > 0
                    and match.games > 0
                    and match.win_rate >= profile.ladder.screen_threshold
                ):
                    confirm_config = replace(
                        arena_config,
                        games=profile.ladder.confirm_games,
                        opening_seed=gate_seed + 10_000_000,
                    )
                    confirm_match = _arena_match(
                        export_weights(),
                        champion_model, device, confirm_config, tag,
                        champion_tag or "unknown",
                        on_progress=_gate_progress,
                        on_game=lambda record, _iteration=iteration, _tag=tag, _champion=champion_tag: _archive_gate_game(
                            profile,
                            data_dir=data_dir,
                            run_id=resolved_run_id,
                            iteration=_iteration,
                            record=record,
                            candidate_tag=_tag,
                            champion_tag=_champion or "unknown",
                            stage="confirm",
                        ),
                    )
                    arena_games_total += confirm_match.games
                    log.info(
                        "[GATE] %s confirmation: %dW-%dD-%dL of %d (fresh openings)",
                        tag, confirm_match.wins, confirm_match.draws,
                        confirm_match.losses, confirm_match.games,
                    )
                last_match = match
                last_confirm_match = confirm_match
                arena_games_total += match.games
                candidate_elo_post, champion_elo_post = update_elo(
                    provisional_elo, champion_elo, match, profile.ladder.k_factor
                )
                # U9: both parties take a Glicko-2 update from the same games â€”
                # the candidate keeps its own record even when it does not
                # promote (previously candidates had no rating record at all).
                candidate_glicko = GlickoRating()
                candidate_glicko, champion_glicko = update_match_pair(
                    candidate_glicko, champion_glicko or GlickoRating(), match
                )
                # Preserve the defeated champion's post-match record separately
                # from the live identity before a promotion overwrites it.
                last_opponent_glicko = champion_glicko
                decision = decide_promotion(match, candidate_glicko, profile.ladder)
                last_decision = decision
                # WP6 stage 2 (extracted): combine screen + confirmation and
                # demand a Wilson lower bound above the configured floor.
                outcome = finalize_promotion(match, confirm_match, decision, profile.ladder)
                promote = outcome.promote
                # The live champion Elo follows the rating identity that holds
                # the title: the promoted candidate's post-match rating, or the
                # reigning champion's post-match rating when it holds.
                champion_elo = candidate_elo_post if promote else champion_elo_post
                if confirm_match is not None:
                    log.info(
                        "[GATE] %s combined score %.3f over %d games, Wilson LB %.3f -> %s",
                        tag, outcome.combined_score, match.games + confirm_match.games,
                        outcome.wilson_lb, "promote" if promote else "hold",
                    )
                gate_ledger_entry = LedgerEntry(
                    run_id=resolved_run_id,
                    regime=regime.name,
                    checkpoint=tag,
                    opponent=champion_tag or "unknown",
                    games=match.games,
                    wins=match.wins,
                    draws=match.draws,
                    elo=champion_elo if promote else None,
                    glicko_r=candidate_glicko.r,
                    glicko_rd=candidate_glicko.rd,
                    losses=match.losses,
                    promoted=promote,
                    confirm_games=confirm_match.games if confirm_match is not None else 0,
                    confirm_wins=confirm_match.wins if confirm_match is not None else 0,
                    confirm_draws=confirm_match.draws if confirm_match is not None else 0,
                    confirm_losses=confirm_match.losses if confirm_match is not None else 0,
                    openings=list(match.openings),
                    confirm_openings=(
                        list(confirm_match.openings) if confirm_match is not None else []
                    ),
                )
                if promote:
                    # F-1 (audit): freeze the promoted candidate from its
                    # just-saved checkpoint; never alias the live model.
                    champion_model = _champion_snapshot(ckpt_path, device, model)
                    champion_tag = tag
                    champion_ckpt_path = ckpt_path  # FB-2: tag/path as one pair
                    # The live champion's rating identity moves with the tag:
                    # ledger replay assigns the promoted candidate its
                    # candidate_glicko record, so live state must match it.
                    champion_glicko = candidate_glicko
                    log.info(
                        "[GATE] %s promoted (%s: score %.3f, llr %.3f in [%.3f, %.3f], rd %.1f)",
                        tag,
                        decision.reason,
                        match.win_rate,
                        decision.llr,
                        decision.lower,
                        decision.upper,
                        candidate_glicko.rd,
                    )
                else:
                    log.info(
                        "[GATE] champion %s holds (%s: score %.3f vs %.2f, llr %.3f, rd %.1f)",
                        champion_tag,
                        decision.reason,
                        match.win_rate,
                        profile.ladder.promote_win_rate,
                        decision.llr,
                        candidate_glicko.rd,
                    )

            # --- champion + metrics feed -------------------------------------
            # FB-2: tag and path come from the SAME resolved checkpoint object
            # (`champion_ckpt_path` moves with `champion_tag` at every
            # baseline/promote/hold), and the writer asserts
            # `tag == Path(path).stem` before touching champion.json â€” a
            # champion that HOLDS keeps its own checkpoint's pointer, never
            # the losing candidate's path under the champion's tag (the
            # observed corruption).
            assert champion_ckpt_path is not None, "champion resolved without its checkpoint path"
            ledger_rows = [*ledger.read(), gate_ledger_entry.to_dict()]
            elo_map = recompute_elos(ledger_rows, profile.ladder.base_elo, profile.ladder.k_factor)
            glicko_map = recompute_glickos(ledger_rows)
            summary.arena_games = arena_games_total
            summary.champion = champion_tag
            summary.elo = champion_elo
            metrics_payload: dict[str, object] = {
                "elo": summary.elo,
                "win_rate": last_match.win_rate if last_match is not None else None,
                "games_played": summary.games_played + arena_games_total,
                "arena_games": arena_games_total,
                "loss": summary.final_loss,
                "champion": champion_tag,
                "regime": regime.name,
                "checkpoints": {k: round(v, 1) for k, v in elo_map.items()},
                # U9: per-checkpoint Glicko records + the champion's own record
                # + the last gate's SPRT state, for the Watch/metrics feed.
                "glicko": {
                    k: {"r": round(v.r, 1), "rd": round(v.rd, 1)} for k, v in glicko_map.items()
                },
                "champion_glicko": (
                    champion_glicko.to_dict() if champion_glicko is not None else None
                ),
                "sprt": last_decision.to_dict() if last_decision is not None else None,
                "run_id": resolved_run_id,
                "source": "trainer",
                "elo_estimator": "per-game-v1",
                "parallel_games": effective_parallel,
            }

            # --- FS-6 journal: one event per arena gate ----------------------
            # Arena events carry the full required key set too (loss family
            # reflects the iteration that produced this checkpoint). U9 adds
            # the SPRT state (LLR + bounds + verdict), both parties' Glicko
            # records, and the match-size honesty report so the feed can show
            # what the gate size can actually claim.
            candidate_glicko_after = (
                glicko_map.get(tag, GlickoRating()) if last_match is not None else (champion_glicko or GlickoRating())
            )
            champion_glicko_after = (
                last_opponent_glicko
                if last_opponent_glicko is not None
                else (champion_glicko or GlickoRating())
            )
            honesty = (
                match_honesty(candidate_glicko_after, champion_glicko_after, last_match.games)
                if last_match is not None
                else None
            )
            gate_event: dict[str, object] | None = None
            if not _journal_has_gate_event(
                journal,
                run_id=resolved_run_id,
                checkpoint=tag,
                opponent=opponent_for_event,
            ):
                gate_event = build_gate_journal_event(
                    GateEventInputs(
                        iteration=iteration,
                        checkpoint_tag=tag,
                        opponent=opponent_for_event,
                        match=last_match,
                        promote=promote,
                        decision=last_decision,
                        candidate_glicko=candidate_glicko_after,
                        champion_glicko=champion_glicko_after,
                        honesty=honesty,
                        sprt_elo0=profile.ladder.sprt_elo0,
                        sprt_elo1=profile.ladder.sprt_elo1,
                        sprt_alpha=profile.ladder.sprt_alpha,
                        sprt_beta=profile.ladder.sprt_beta,
                        champion_elo=champion_elo,
                        loss=last_loss,
                        policy_loss=last_policy_loss,
                        value_loss=last_value_loss,
                        encoder_version=encoder_version,
                        regime=regime.name,
                        run_id=resolved_run_id,
                        confirm_match=last_confirm_match,
                    )
                )

            # --- transaction: marker -> resumable state -> durable side effects
            # The state is saved BEFORE ledger/journal/champion/metrics writes.
            # A crash before the state save leaves no side effects (the marker
            # is discarded and the iteration replays); a crash after it is
            # reconciled idempotently from the marker on startup.
            pending_gate_payload: dict[str, object] = {
                "iteration": iteration,
                "run_id": resolved_run_id,
                "ledger_entry": gate_ledger_entry.to_dict(),
                "journal_event": gate_event,
                "champion": {
                    "tag": champion_tag or tag,
                    "checkpoint_path": str(champion_ckpt_path),
                    "elo": champion_elo,
                    "glicko": (
                        champion_glicko.to_dict() if champion_glicko is not None else None
                    ),
                    "run_id": resolved_run_id,
                },
                "metrics": metrics_payload,
            }
            pending_gate_path = paths.root / GATE_PENDING_FILENAME
            pending_gate_bytes = json.dumps(
                pending_gate_payload, sort_keys=True, allow_nan=False
            ).encode("utf-8")
            _atomic_write_bytes(
                pending_gate_path,
                lambda fh, data=pending_gate_bytes: fh.write(data),
            )
            fsync_directory(paths.root)
            # Refresh the wall clock AFTER the arena gate: gate runtime counts
            # toward elapsed minutes and the snapshot marker must record the
            # post-gate minute so a gate finishing just after a marker cannot
            # leave the marker due for an immediate back-to-back gate.
            elapsed_minutes = _elapsed_minutes_now()
            last_snapshot_minute = max([elapsed_minutes, *due_markers])
            buffer_omitted: list[bool] = []
            persisted_claims_out: list[list[str]] = []
            spool_claims_for_save, claim_distances = _spool_claim_state_for_save()
            save_run_state(
                paths,
                iterations_completed=iteration + 1,
                model=model,
                optimizer=optimizer,
                buffer=buffer,
                play_rng=play_rng,
                steps=summary.steps,
                games_played=summary.games_played,
                champion_tag=champion_tag,
                champion_elo=champion_elo,
                profile=profile,
                champion_glicko=champion_glicko.to_dict() if champion_glicko is not None else None,
                ema_state=ema.state_dict() if ema is not None else None,
                spool_claims=spool_claims_for_save,
                replay_rng_state=(
                    buffer.rng_state() if replay_backend == "engine" else None
                ),
                replay_backend=replay_backend,
                arena_games_total=arena_games_total,
                last_snapshot_minute=last_snapshot_minute,
                elapsed_minutes=elapsed_minutes,
                journal_slots=journal_slots,
                regime=regime,
                buffer_omitted_out=buffer_omitted,
                spool_claim_distances_from_end=claim_distances,
                committed_claims_out=persisted_claims_out,
            )
            _apply_gate_pending(
                pending_gate_payload,
                ledger=ledger,
                metrics=metrics,
                journal=journal,
                champion_file=champion_file,
                device=device,
                champion_model=champion_model,
            )
            pending_gate_path.unlink(missing_ok=True)
            _handle_claim_commit(
                persisted_claims_out,
                bool(buffer_omitted and buffer_omitted[0]),
                context="gate",
            )

            # --- FS-5: per-regime HF publish (no-op without HF_TOKEN) --------
            if regime.hf_repo:
                upload_checkpoint(
                    regime.hf_repo,
                    ckpt_path,
                    metadata={
                        "regime": regime.name,
                        "run_id": resolved_run_id,
                        "tag": tag,
                        "steps": summary.steps,
                        "games_played": summary.games_played,
                        "elo": champion_elo if promote else None,
                        "config_hash": regime.to_dict(),
                    },
                )
            iteration += 1
            iteration_games = 0
            iteration_collect_seconds = 0.0
    finally:
        heartbeat_stop.set()
        if heartbeat_thread is not None and heartbeat_thread.ident is not None:
            heartbeat_thread.join(timeout=5.0)
        if queued_evaluator is not None:
            queued_evaluator.close()
        if tb_corrector is not None:
            tb_corrector.close()
        provider.close()
        journal.close()  # FS-6b: release the persistent stream handle

    _beat("done", iteration=profile.iterations)
    summary.elapsed_seconds = time.monotonic() - started
    summary.iterations_completed = profile.iterations - iteration_start
    if collect_seconds_total > 0 and session_games > 0:
        summary.games_per_hour = session_games / collect_seconds_total * 3600.0
    log.info(
        "[RUN] %s/%s done in %.1fs: checkpoints=%s champion=%s elo=%s games/h=%.1f",
        regime.name,
        resolved_run_id,
        summary.elapsed_seconds,
        summary.checkpoints,
        summary.champion,
        summary.elo,
        summary.games_per_hour or 0.0,
    )
    return summary


def _archive_game_safe(**kwargs: object) -> None:
    """Best-effort archive write; a DB problem must never stop training."""
    try:
        from .archive import archive_game

        archive_game(**kwargs)  # type: ignore[arg-type]
    except Exception:
        log.exception("[ARCHIVE] failed to persist training game")


def _archive_selfplay_games(
    profile: TrainingProfile,
    *,
    data_dir: str | Path,
    run_id: str,
    games: list[object],
    game_offset: int,
) -> None:
    if not profile.archive_games or not profile.archive_selfplay:
        return
    from .archive import archive_game_id

    db_path = Path(profile.archive_db_path) if profile.archive_db_path else Path(data_dir) / "gambit.db"
    for index, game in enumerate(games):
        result = str(getattr(game, "result", "*"))
        if profile.archive_decisive_only and result == "1/2-1/2":
            continue
        game_number = game_offset + index + 1
        ply_count = int(getattr(game, "ply_count", 0))
        raw_termination = getattr(game, "termination", None)
        termination = str(raw_termination) if raw_termination else (
            "max-plies" if ply_count >= profile.max_plies else "game-over"
        )
        raw_opponent = getattr(game, "opponent", None)
        opponent = str(raw_opponent) if raw_opponent else "self"
        strength = str(raw_opponent) if raw_opponent else "self-play"
        label = f"{run_id} self-play" if raw_opponent is None else f"{run_id} vs {opponent}"
        initial_fen = getattr(game, "opening_fen", None) or DEFAULT_INITIAL_FEN
        _archive_game_safe(
            db_path=db_path,
            game_id=archive_game_id(run_id, "selfplay", game_number),
            kind="selfplay",
            sans=list(getattr(game, "moves", ())),
            result=result,
            termination=termination,
            white=label,
            black=label,
            opponent=opponent,
            strength=strength,
            model_id=run_id,
            event=label,
            initial_fen=initial_fen,
        )


def _archive_gate_game(
    profile: TrainingProfile,
    *,
    data_dir: str | Path,
    run_id: str,
    iteration: int,
    record: MatchGameRecord,
    candidate_tag: str,
    champion_tag: str,
    stage: str = "gate",
) -> None:
    if not profile.archive_games:
        return
    from .archive import archive_game_id

    white = candidate_tag if record.candidate_color == "white" else champion_tag
    black = champion_tag if record.candidate_color == "white" else candidate_tag
    db_path = Path(profile.archive_db_path) if profile.archive_db_path else Path(data_dir) / "gambit.db"
    _archive_game_safe(
        db_path=db_path,
        game_id=archive_game_id(
            run_id, "champion", f"i{iteration}", stage, f"g{record.game_index}"
        ),
        kind="champion",
        sans=list(record.sans),
        result=record.result,
        termination=record.termination,
        white=white,
        black=black,
        opponent=champion_tag,
        strength="champion-gate",
        model_id=candidate_tag,
        event=f"{run_id} champion {stage}",
        initial_fen=record.opening_fen or DEFAULT_INITIAL_FEN,
    )


def _arena_match(
    candidate: GambitNet,
    champion: GambitNet,
    device: torch.device,
    arena_config: ArenaConfig,
    candidate_tag: str,
    champion_tag: str,
    *,
    on_progress: Callable[[int, int], None] | None = None,
    on_game: Callable[[MatchGameRecord], None] | None = None,
) -> MatchResult:
    """Candidate vs champion, both colors, reduced sims (Â§5.1)."""
    arena = Arena(
        BatchNNEvaluator(candidate, device),
        BatchNNEvaluator(champion, device),
        arena_config,
        on_game=on_game,
    )
    return arena.match(candidate_tag, champion_tag, on_progress=on_progress)


def _save_champion(
    champion_file: Path,
    model: GambitNet,
    tag: str,
    elo: float,
    run_id: str,
    checkpoint_path: Path,
    glicko: GlickoRating | None = None,
    generation: int | None = None,
) -> None:
    """champion.json is a POINTER to the champion checkpoint (.pt holds weights).

    U9: carries the champion lineage's Glicko record additively (`glicko`
    key) so a fresh run seeding from the pointer continues the rating
    series; older pointers without the key are read fine.

    FB-2: `tag` and `checkpoint_path` must be one resolved checkpoint object.
    The writer asserts ``tag == Path(checkpoint_path).stem`` BEFORE writing â€”
    a divergent pair (champion's tag under a different checkpoint's path, the
    corruption observed on runs/scratch/champion.json) raises instead of
    poisoning every downstream reader (resume champion load, warm start,
    bench scripts).
    """
    resolved = Path(checkpoint_path)
    if tag != resolved.stem:
        raise ValueError(
            "champion pointer integrity (FB-2): refusing to write "
            f"{champion_file} â€” tag {tag!r} does not match checkpoint "
            f"filename {resolved.name!r}; tag and path must come from the "
            "same resolved checkpoint object"
        )
    if not math.isfinite(float(elo)):
        raise ValueError(f"refusing to write non-finite champion elo {elo!r}")
    champion_file.parent.mkdir(parents=True, exist_ok=True)
    payload = json.dumps(
        {
            "tag": tag,
            "checkpoint_path": str(checkpoint_path),
            "elo": elo,
            "glicko": glicko.to_dict() if glicko is not None else None,
            "run_id": run_id,
            "model_config": model.config.to_dict(),
            "updated_at": time.time(),
        },
        allow_nan=False,
    ).encode("utf-8")
    # Same atomic protocol as checkpoints: a torn champion.json must never
    # replace the last valid pointer (and its Elo lineage) on disk.
    _atomic_write_bytes(champion_file, lambda fh: fh.write(payload))
    fsync_directory(champion_file.parent)

    # Plan Â§9 step 1 (additive): also publish the same checkpoint as an
    # immutable, verified manifest bundle + channel pointer. Today's files
    # remain authoritative; manifest serving is preferred once present.
    # Best-effort: a manifest failure must never break the training run.
    try:
        from training.engine.publishing import (
            default_artifacts_root,
            default_channel,
            publish_champion_manifest_best_effort,
        )

        publish_champion_manifest_best_effort(
            default_artifacts_root(),
            resolved,
            tag=tag,
            elo=elo,
            regime=champion_file.parent.name,
            run_id=run_id,
            model_config=model.config.to_dict(),
            glicko=glicko.to_dict() if glicko is not None else None,
            generation=generation,
            channel=default_channel(),
        )
    except Exception:  # pragma: no cover - defensive: publication is optional
        log.warning("champion manifest publication skipped (non-fatal)", exc_info=True)


def _apply_gate_pending(
    pending: dict[str, object],
    *,
    ledger: ArenaLedger,
    metrics: MetricsWriter,
    journal: TrainingJournal,
    champion_file: Path,
    device: torch.device,
    champion_model: GambitNet | None = None,
) -> None:
    """Idempotently apply a committed gate's durable side effects."""
    champion = pending.get("champion")
    champion_elo: float | None = None
    if isinstance(champion, dict):
        champion_elo = float(champion["elo"])
        if not math.isfinite(champion_elo):
            raise ValueError(
                f"gate pending marker has non-finite champion elo {champion_elo!r}"
            )
    entry_data = pending.get("ledger_entry")
    if not isinstance(entry_data, dict):
        raise TypeError("gate pending marker is missing ledger_entry")
    ledger.append(LedgerEntry(**entry_data))
    event = pending.get("journal_event")
    if isinstance(event, dict):
        run_id = str(event.get("run_id", ""))
        checkpoint = str(event.get("checkpoint", ""))
        opponent = str(event.get("opponent", ""))
        if not _journal_has_gate_event(
            journal, run_id=run_id, checkpoint=checkpoint, opponent=opponent
        ):
            journal.append(event, durable=True)
    if isinstance(champion, dict):
        assert champion_elo is not None
        ckpt_path = Path(str(champion["checkpoint_path"]))
        tag = str(champion["tag"])
        elo = champion_elo
        run_id = str(champion.get("run_id", ""))
        glicko_data = champion.get("glicko")
        glicko = (
            GlickoRating.from_dict(glicko_data)
            if isinstance(glicko_data, dict)
            else None
        )
        pointer = _load_champion_pointer(champion_file)
        glicko_payload = glicko_data if isinstance(glicko_data, dict) else None
        already_pointer = (
            pointer is not None
            and Path(pointer[0]) == ckpt_path
            and abs(pointer[1] - elo) < 1e-9
            and pointer[2] == glicko_payload
        )
        if not already_pointer:
            model = champion_model
            if model is None:
                loaded = _load_champion(ckpt_path, device)
                if loaded is None:
                    raise RuntimeError(
                        f"gate pending marker cannot be reconciled: champion "
                        f"checkpoint {ckpt_path} is unreadable"
                    )
                model = loaded[0]
            if model is not None:
                _save_champion(
                    champion_file,
                    model,
                    tag,
                    elo,
                    run_id,
                    ckpt_path,
                    glicko,
                    generation=int(pending.get("iteration", 0)),
                )
    metrics_payload = pending.get("metrics")
    if isinstance(metrics_payload, dict):
        metrics.update(**metrics_payload)
