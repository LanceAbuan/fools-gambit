"""Neural opponent "nn" (FS-1): manifest-first champion loading + MCTS reply.

Resolution is manifest-first: a published artifact channel wins, with the
legacy ``runs/<regime>/champion.json`` pointers as fallback. The resolved
:class:`~server.model_registry.ModelRef` is the unit of identity, so a play
session can pin one model for its lifetime instead of silently switching when
a newer champion is published mid-game.

Reload: the current channel is checked on every move request; a new model id
loads atomically under the module lock. A failed load keeps the previous
current champion serving. Pinned sessions load by id and never follow the
current channel.

Device: CUDA when available, else CPU. The blocking MCTS search runs inside
``asyncio.to_thread`` under the session's lock in :mod:`server.engine`,
mirroring the Stockfish path; a crashed/missing model degrades to the Fool
for that move (never strands a live game).

Torch/training imports are lazy so API boot stays fast and no NN game pays
the import unless a model is actually used.
"""
from __future__ import annotations

import asyncio
import logging
import threading
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Any

import chess

from . import config
from .model_registry import (
    ModelRef,
    legacy_model_from_pointer,
    resolve_legacy_models,
    verify_bundle,
)
from .model_registry import (
    resolve_model as registry_resolve_model,
)
from .model_registry import (
    resolve_model_by_id as registry_resolve_model_by_id,
)

if TYPE_CHECKING:
    from .engine import Session

log = logging.getLogger(__name__)

CHAMPION_FILENAME = "champion.json"
DEFAULT_STRENGTH = "curious"
DEFAULT_ELO = 800.0

# FS-1 sims ladder, mirroring the Stockfish skill presets (wandering/curious/enlightened).
NN_SIMS: dict[str, int] = {"wandering": 32, "curious": 96, "enlightened": 256}
# One GPU evaluator; cap concurrent searches so anonymous NN games cannot
# queue unbounded worker threads behind the model.
_NN_SLOTS = threading.BoundedSemaphore(2)


@dataclass(frozen=True)
class Champion:
    """A loaded champion: model + evaluator + provenance (immutable snapshot)."""

    model: Any  # training.model.GambitNet (loosely typed: torch stays a lazy import)
    evaluator: Any  # training.selfplay.BatchNNEvaluator
    device: Any  # torch.device
    tag: str
    elo: float
    regime: str
    mtime: float  # channel/pointer mtime this load is keyed on
    model_id: str = ""
    source: str = "legacy"
    generation: int | None = None


def _resolve_ckpt_path(raw: object) -> Path | None:
    """Checkpoint path from a pointer's ``checkpoint_path`` (relative → repo root)."""
    if not isinstance(raw, str) or not raw:
        return None
    path = Path(raw)
    if not path.is_absolute():
        path = config.ROOT / path
    return path if path.is_file() else None


def _load_champion(pointer: Path, mtime: float) -> Champion:
    """Build a :class:`Champion` from a legacy champion.json pointer."""
    ref = legacy_model_from_pointer(pointer, repo_root=config.ROOT)
    if ref is None:
        raise FileNotFoundError(f"champion pointer {pointer} has no readable checkpoint")
    return _load_ref(ref)


def _load_ref(ref: ModelRef) -> Champion:
    """Load one resolved model reference (blocking I/O + torch)."""
    import torch

    from training.model import GambitNet, ModelConfig
    from training.selfplay import BatchNNEvaluator

    if ref.manifest is not None:
        if ref.bundle_dir is None:
            raise ValueError(f"manifest model {ref.model_id} has no bundle directory")
        verify_bundle(ref.manifest, ref.bundle_dir)
    payload = torch.load(ref.checkpoint_path, map_location="cpu", weights_only=False)
    config_data = ref.model_config if ref.source == "manifest" and ref.model_config is not None else payload["config"]
    model_config = ModelConfig.from_dict(config_data)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = GambitNet(model_config).to(device)
    model.load_state_dict(payload["model_state"])
    model.eval()
    tag = ref.tag if ref.source == "manifest" else str(payload.get("tag", ref.tag))
    return Champion(
        model=model,
        evaluator=BatchNNEvaluator(model, device),
        device=device,
        tag=tag,
        elo=ref.elo,
        regime=ref.regime,
        mtime=ref.mtime,
        model_id=ref.model_id,
        source=ref.source,
        generation=ref.generation,
    )


class ModelServer:
    """Thread-safe model registry/loader with per-id champion caching."""

    def __init__(self) -> None:
        self._mutex = threading.RLock()
        self._champion: Champion | None = None
        self._champions: dict[str, Champion] = {}
        self._refs: dict[str, ModelRef] = {}
        # Failed manifest model_id -> legacy fallback champion model_id. Once a
        # manifest fails to load, repeated current()/pinned lookups reuse the
        # cached fallback instead of re-hashing/reloading the broken bundle.
        self._fallback_ids: dict[str, str] = {}
        # Failed model_id -> legacy top model_id at failure time. Only
        # deterministic load failures are cached; transient errors retry.
        self._failed_models: dict[str, str | None] = {}
        self._current_id: str | None = None

    # -- resolution ---------------------------------------------------------

    def resolve_model(self, *, verify: bool = False) -> ModelRef | None:
        """Manifest-first current model reference (legacy fallback)."""

        ref = registry_resolve_model(
            config.ARTIFACTS_DIR,
            config.RUNS_DIR,
            repo_root=config.ROOT,
            channel=config.ARTIFACT_CHANNEL,
            verify=verify,
        )
        if ref is not None:
            self._refs[ref.model_id] = ref
        return ref

    def resolve_model_by_id(self, model_id: str, *, verify: bool = False) -> ModelRef | None:
        """Resolve a pinned model id, independent of the current channel."""

        if not verify:
            cached = self._refs.get(model_id)
            if cached is not None:
                return cached
        ref = registry_resolve_model_by_id(
            model_id,
            config.ARTIFACTS_DIR,
            config.RUNS_DIR,
            repo_root=config.ROOT,
            verify=verify,
        )
        if ref is not None:
            self._refs[ref.model_id] = ref
        return ref

    def resolve_model_ref(self, *, verify: bool = False) -> ModelRef | None:
        """Alias for :meth:`resolve_model` for callers that prefer the noun."""

        return self.resolve_model(verify=verify)

    def current_model_id(self) -> str | None:
        """The current channel's model id, if any."""

        ref = self.resolve_model()
        return ref.model_id if ref is not None else self._current_id

    def resolve_champion(self) -> tuple[Path, float] | None:
        """Legacy ``(champion.json, mtime)`` resolution, newest valid pointer.

        Kept for compatibility with callers/tests that inspect the legacy
        pointer directly. Serving itself is manifest-first via
        :meth:`resolve_model`.
        """

        refs = resolve_legacy_models(config.RUNS_DIR, repo_root=config.ROOT)
        if not refs:
            return None
        ref = refs[0]
        if ref.pointer_path is None:
            return None
        return ref.pointer_path, ref.mtime

    def available(self) -> bool:
        """Whether any manifest or legacy model can be served."""

        return self.resolve_model() is not None

    def _legacy_top_id(self) -> str | None:
        legacy = resolve_legacy_models(config.RUNS_DIR, repo_root=config.ROOT)
        return legacy[0].model_id if legacy else None

    @staticmethod
    def _permanent_load_error(error: BaseException) -> bool:
        return isinstance(
            error,
            (ValueError, KeyError, TypeError, FileNotFoundError, EOFError),
        )

    def _failed_cache_matches(self, ref: ModelRef) -> bool:
        if ref.model_id not in self._failed_models:
            return False
        if self._legacy_top_id() != self._failed_models[ref.model_id]:
            self._failed_models.pop(ref.model_id, None)
            return False
        return True

    @property
    def loaded(self) -> Champion | None:
        """The in-memory current champion (None before first use / shutdown)."""

        return self._champion

    def current(self, model_id: str | None = None) -> Champion | None:
        """Current champion, or a specific pinned model when ``model_id`` is given.

        With no argument this is the manifest-first current channel, reloading
        when its model id changes. A failed load keeps the previous current
        champion serving. Passing ``model_id`` delegates to :meth:`for_model`
        and never changes the current channel selection.
        """

        if model_id is not None:
            return self.for_model(model_id)
        with self._mutex:
            ref = self.resolve_model()
            if ref is None:
                return self._champion  # pointer/channel removed: keep serving memory
            self._refs[ref.model_id] = ref
            fallback_id = self._fallback_ids.get(ref.model_id)
            if fallback_id is not None:
                legacy = resolve_legacy_models(config.RUNS_DIR, repo_root=config.ROOT)
                if legacy and legacy[0].model_id != fallback_id:
                    # A newer legacy champion was published while the manifest
                    # stayed broken; refresh instead of serving the stale one.
                    refreshed = self._legacy_fallback(ref)
                    if refreshed is not None:
                        self._champion = refreshed
                        self._current_id = refreshed.model_id
                        return refreshed
                    self._fallback_ids.pop(ref.model_id, None)
                    fallback_id = None
                else:
                    fallback = self._champions.get(fallback_id)
                    if fallback is not None:
                        self._champion = fallback
                        self._current_id = fallback.model_id
                        return fallback
                    self._fallback_ids.pop(ref.model_id, None)
            if self._failed_cache_matches(ref):
                return self._champion
            if self._champion is not None and self._current_id == ref.model_id:
                return self._champion
            cached = self._champions.get(ref.model_id)
            if cached is not None:
                self._champion = cached
                self._current_id = ref.model_id
                return cached
            champion = self._load_with_fallback(ref)
            if champion is None:
                return self._champion
            self._champion = champion
            self._current_id = champion.model_id
            return champion

    def for_model(self, model_id: str) -> Champion | None:
        """Load/cache one pinned model id; never follows the current channel."""

        with self._mutex:
            cached = self._champions.get(model_id)
            if cached is not None:
                # Compatibility: loaded() tracks the most recently used model;
                # current() still re-resolves the channel on the next call.
                self._champion = cached
                self._current_id = cached.model_id
                return cached
            fallback_id = self._fallback_ids.get(model_id)
            if fallback_id is not None:
                legacy = resolve_legacy_models(config.RUNS_DIR, repo_root=config.ROOT)
                if legacy and legacy[0].model_id != fallback_id:
                    ref = self._refs.get(model_id)
                    if ref is not None and ref.source == "manifest":
                        refreshed = self._legacy_fallback(ref)
                        if refreshed is not None:
                            self._champion = refreshed
                            self._current_id = refreshed.model_id
                            return refreshed
                    self._fallback_ids.pop(model_id, None)
                    fallback_id = None
                else:
                    fallback = self._champions.get(fallback_id)
                    if fallback is not None:
                        self._champion = fallback
                        self._current_id = fallback.model_id
                        return fallback
                    self._fallback_ids.pop(model_id, None)
            ref = self._refs.get(model_id)
            if ref is None:
                ref = self.resolve_model_by_id(model_id)
            if ref is None:
                return None
            if self._failed_cache_matches(ref):
                return None
            try:
                champion = self._load_ref(ref)
            except Exception as exc:
                log.exception("failed to load pinned model %s", model_id)
                if ref.source != "manifest":
                    if self._permanent_load_error(exc):
                        self._failed_models[ref.model_id] = self._legacy_top_id()
                    return None
                champion = self._legacy_fallback(ref, cause=exc)
                if champion is None:
                    return None
            else:
                self._failed_models.pop(model_id, None)
                self._champions[model_id] = champion
            self._champion = champion
            self._current_id = champion.model_id
            return champion

    def champion_for_session(self, session: Session) -> Champion:
        """The model this session must use, honoring its pin when present."""

        model_id = getattr(session, "model_id", None)
        if model_id:
            champion = self.for_model(model_id)
            if champion is None:
                log.warning("pinned model %s unavailable; using current champion", model_id)
                champion = self.current()
            if champion is None:
                raise RuntimeError(f"pinned model unavailable: {model_id}")
            return champion
        champion = self.current()
        if champion is None:
            raise RuntimeError("no trained model available")
        return champion

    def _legacy_fallback(
        self, ref: ModelRef, *, cause: BaseException | None = None
    ) -> Champion | None:
        """Cached legacy fallback for a broken manifest ref."""
        legacy = resolve_legacy_models(config.RUNS_DIR, repo_root=config.ROOT)
        if not legacy:
            if cause is not None and self._permanent_load_error(cause):
                self._failed_models[ref.model_id] = None
            self._fallback_ids.pop(ref.model_id, None)
            return None
        fallback = legacy[0]
        self._refs[fallback.model_id] = fallback
        champion = self._champions.get(fallback.model_id)
        if champion is None:
            try:
                champion = self._load_ref(fallback)
            except Exception as fallback_error:
                log.exception("legacy fallback model %s also failed", fallback.model_id)
                if (cause is not None and self._permanent_load_error(cause)) or (
                    self._permanent_load_error(fallback_error)
                ):
                    self._failed_models[ref.model_id] = fallback.model_id
                self._fallback_ids.pop(ref.model_id, None)
                return None
        self._failed_models.pop(ref.model_id, None)
        self._fallback_ids[ref.model_id] = fallback.model_id
        return champion

    def _load_with_fallback(self, ref: ModelRef) -> Champion | None:
        """Load ``ref``; on manifest failure fall back to the legacy pointer."""

        try:
            champion = self._load_ref(ref)
        except Exception as exc:
            log.exception("failed to load %s model %s", ref.source, ref.model_id)
            if ref.source == "manifest":
                return self._legacy_fallback(ref, cause=exc)
            if self._permanent_load_error(exc):
                self._failed_models[ref.model_id] = self._legacy_top_id()
            return None
        self._failed_models.pop(ref.model_id, None)
        self._champions[ref.model_id] = champion
        return champion

    def _load_ref(self, ref: ModelRef) -> Champion:
        champion = _load_ref(ref)
        self._champions[ref.model_id] = champion
        return champion

    # -- inference ----------------------------------------------------------

    def best_move(self, session: Session) -> chess.Move | None:
        """Blocking NN reply for the session's side to move. Runs on a worker thread.

        Raises ``RuntimeError`` when no champion can be loaded — the engine
        caller degrades that move to the Fool (mirrors the Stockfish crash path).
        """

        board = session.board
        if board.is_game_over():
            return None
        champion = self.champion_for_session(session)
        from training.selfplay import MCTSSearch, SearchConfig

        if not _NN_SLOTS.acquire(timeout=0.05):
            raise RuntimeError("nn search capacity reached; try again shortly")
        try:
            sims = NN_SIMS.get(session.strength, NN_SIMS[DEFAULT_STRENGTH])
            search = MCTSSearch(
                champion.evaluator,
                SearchConfig(num_simulations=sims, root_noise=False),
            )
            return search.search(board).chosen_move
        finally:
            _NN_SLOTS.release()

    def shutdown(self) -> None:
        """Drop loaded models and free device memory (app shutdown / tests)."""

        with self._mutex:
            champions = list(self._champions.values())
            if self._champion is not None and all(
                self._champion is not item for item in champions
            ):
                champions.append(self._champion)
            self._champions.clear()
            self._refs.clear()
            self._fallback_ids.clear()
            self._failed_models.clear()
            self._champion = None
            self._current_id = None
        for champion in champions:
            try:
                device_type = champion.device.type
                if device_type == "cuda":
                    import torch

                    torch.cuda.empty_cache()
                log.info("champion model released (device %s)", device_type)
            except Exception:
                log.debug("champion cleanup failed", exc_info=True)


_singleton = ModelServer()


def resolve_model(*, verify: bool = False) -> ModelRef | None:
    """Singleton: manifest-first current model reference."""

    return _singleton.resolve_model(verify=verify)


def resolve_model_by_id(model_id: str, *, verify: bool = False) -> ModelRef | None:
    """Singleton: resolve one pinned model id."""

    return _singleton.resolve_model_by_id(model_id, verify=verify)


def resolve_champion() -> tuple[Path, float] | None:
    """Singleton: newest valid legacy champion pointer."""

    return _singleton.resolve_champion()


def available() -> bool:
    """Singleton: whether any manifest or legacy model exists."""

    return _singleton.available()


def loaded() -> Champion | None:
    """Singleton: the in-memory current champion, if any."""

    return _singleton.loaded


def current(model_id: str | None = None) -> Champion | None:
    """Singleton: current champion, or a pinned model when ``model_id`` is given."""

    return _singleton.current(model_id)


def for_model(model_id: str) -> Champion | None:
    """Singleton: load/cache one pinned model id."""

    return _singleton.for_model(model_id)


def best_move(session: Session) -> chess.Move | None:
    """Singleton: blocking NN reply (see :meth:`ModelServer.best_move`)."""

    return _singleton.best_move(session)


async def warmup_async() -> None:
    """Startup pre-warm: load the champion off the event loop (no-op without one).

    Keeps the first NN move inside the < 2s gate — otherwise torch/CUDA init
    + model load land inside the user's first move (~3s cold on this box).
    """

    try:
        await asyncio.to_thread(_singleton.current)
    except Exception:  # pre-warm is best-effort; per-move fallback exists
        log.exception("champion pre-warm failed")


def shutdown() -> None:
    """Singleton: release the model + device memory."""

    _singleton.shutdown()


def reset_for_tests() -> None:
    """Test isolation: release any in-memory champion."""

    _singleton.shutdown()