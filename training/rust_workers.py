"""WP-H H4: the Rust self-play worker backend - spool IPC + weight hot-reload.

Topology (the Lc0/KataGo shape: native engine + Python training harness):

    scripts/run_rust_workers.py          pipeline.run_training(selfplay_backend="rust_workers")
      spawns N x scripts/rust_worker.py    drains <run-root>/spool/inbox/*.jsonl
        loop:                              convert -> TrainingBuffer.add (unchanged)
          watch models/latest.json         per iteration: export model -> ONNX
          play ONE selfplay_game                            -> models/latest.json
          write spool JSONL (atomic)

The worker processes are independent Rust-backed interpreters: every per-move
step (rules, encoder v2, MCTS, ONNX inference) runs inside
``gambit_core.selfplay_game`` with the GIL released - Python appears only once
per finished game, to serialize one record to disk.

IPC contract (simplest-robust per WP-H H4): a spool directory, ONE JSONL file
per finished game, written atomically (temp file + ``os.replace``) so the
trainer never reads a partial game. The trainer claims files by renaming them
into ``inbox/processed/`` after a full read+validate; malformed records go to
``inbox/rejected/`` (never crash training; never lose bytes).

Record schema ``gambit.selfplay.v1`` (versioned - bump the id on ANY
breaking change; the reader refuses unknown ids):

    schema            "gambit.selfplay.v1"
    encoding          "f32.le.b64" - board/policy tensors are base64 of raw
                      little-endian float32 bytes (bit-exact round-trip)
    weight_version    the model version the game played against (trainer-
                      exported pointer version); EVERY game is tagged
    worker_id/seed/opening_seed/sims/max_plies/temperature/
    temperature_plies worker + game-reproduction metadata
    opening_fen/result/termination/ply_count/moves/ucis/fens
                      the H3 selfplay_game fields, verbatim
    examples[]        {board_tensor_b64, policy_b64, value} - the exact
                      pipeline.py buffer.add record payload

Weight hot-reload: the trainer exports the current net to
``<run-root>/onnx/model-<weight_version>.onnx`` and publishes
``<run-root>/onnx/latest.json`` (path + sha256 + version) atomically AFTER the
model file is in place. Workers watch the POINTER file (mtime+size), then
verify the model file's hash once against the pointer before adopting it.
Reload decisions happen BETWEEN games only - a worker resolves the pointer
once per loop iteration and hands ONE fixed path to ``selfplay_game``, which
loads its own OrtModel per call, so a game can never mix weights.
"""

from __future__ import annotations

import base64
import contextlib
import hashlib
import json
import logging
import os
import re
import time
import uuid
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Any

import numpy as np

from .durability import fsync_directory, fsync_file

if TYPE_CHECKING:  # heavy torch/chess imports stay lazy (worker CLI imports fast)
    from .selfplay import SelfPlayResult

log = logging.getLogger(__name__)

# --- schema constants -------------------------------------------------------
SPOOL_SCHEMA_ID = "gambit.selfplay.v2"  # WP2: examples carry policy_masked
SPOOL_SCHEMA_IDS = {"gambit.selfplay.v1", "gambit.selfplay.v2"}
SPOOL_ENCODING = "f32.le.b64"

# pipeline.py buffer.add record payload: (104, 8, 8) f32 planes + (4672,) f32
# policy + scalar value in {-1, 0, 1} (the H3/encoder-v2 contract).
BOARD_PLANES = 104
POLICY_MOVES = 4672

INBOX_DIRNAME = "inbox"
CLAIMED_DIRNAME = "claimed"
PROCESSED_DIRNAME = "processed"
REJECTED_DIRNAME = "rejected"
# Internal record key carrying the claim filename through the pipeline. It is
# never written back to the spool and is ignored by schema validation.
CLAIM_KEY = "_spool_claim"

POINTER_FILENAME = "latest.json"


class RecordError(ValueError):
    """A spool record violates the gambit.selfplay.v1 schema."""


class ModelPointerError(RuntimeError):
    """The published model pointer is missing/inconsistent with its file."""


# --- tensor codecs ----------------------------------------------------------


def _b64_encode_f32(arr: np.ndarray) -> str:
    """float32 ndarray -> base64 of its raw little-endian bytes."""
    return base64.b64encode(np.ascontiguousarray(arr, dtype="<f4").tobytes()).decode("ascii")


def _b64_decode_f32(payload: str, shape: tuple[int, ...], what: str) -> np.ndarray:
    try:
        raw = base64.b64decode(payload, validate=True)
    except Exception as exc:  # binascii.Error covers bad base64
        raise RecordError(f"{what}: invalid base64 ({exc})") from exc
    expected = int(np.prod(shape)) * 4
    if len(raw) != expected:
        raise RecordError(f"{what}: decoded {len(raw)} bytes, expected {expected} for {shape}")
    return np.frombuffer(raw, dtype="<f4").reshape(shape).astype(np.float32, copy=True)


# --- record encode / decode / validate --------------------------------------


def game_record_from_rust(
    game: dict[str, Any],
    *,
    weight_version: int,
    worker_id: str,
    seed: int,
    opening_seed: int | None,
    sims: int,
    max_plies: int,
    temperature: float,
    temperature_plies: int,
) -> dict[str, Any]:
    """``gambit_core.selfplay_game`` output dict -> one spool record (schema v1).

    The game dict's examples carry numpy arrays (board_tensor (104, 8, 8) f32,
    policy (4672,) f32, value float); tensors are base64-encoded bit-exactly.
    """
    return {
        "schema": SPOOL_SCHEMA_ID,
        "encoding": SPOOL_ENCODING,
        "weight_version": int(weight_version),
        "worker_id": str(worker_id),
        "seed": int(seed),
        "opening_seed": None if opening_seed is None else int(opening_seed),
        "sims": int(sims),
        "max_plies": int(max_plies),
        "temperature": float(temperature),
        "temperature_plies": int(temperature_plies),
        "opening_fen": game["opening_fen"],
        "result": game["result"],
        "termination": game["termination"],
        "ply_count": int(game["ply_count"]),
        "moves": list(game["moves"]),
        "ucis": list(game["ucis"]),
        "fens": list(game["fens"]),
        "finished_at": time.time(),
        "examples": [
            {
                "board_tensor_b64": _b64_encode_f32(np.asarray(ex["board_tensor"])),
                "policy_b64": _b64_encode_f32(np.asarray(ex["policy"])),
                "value": float(ex["value"]),
                "policy_masked": bool(ex.get("policy_masked", False)),
                "root_value": float(ex.get("root_value", 0.0)),
            }
            for ex in game["examples"]
        ],
    }

def _validate_record_metadata(record: dict[str, Any]) -> None:
    """Structural + range checks that do not require tensor decoding."""
    if not isinstance(record, dict):
        raise RecordError("record must be a JSON object")
    if record.get("schema") not in SPOOL_SCHEMA_IDS:
        raise RecordError(
            f"unsupported schema {record.get('schema')!r} "
            f"(expected one of {sorted(SPOOL_SCHEMA_IDS)})"
        )
    if record.get("encoding") != SPOOL_ENCODING:
        raise RecordError(f"unsupported encoding {record.get('encoding')!r}")
    for key in ("weight_version", "seed", "sims", "max_plies", "ply_count"):
        if not isinstance(record.get(key), int):
            raise RecordError(f"{key} must be an integer, got {record.get(key)!r}")
    for key in ("worker_id", "opening_fen", "result", "termination"):
        if not isinstance(record.get(key), str) or not record.get(key):
            raise RecordError(f"{key} must be a non-empty string")
    if record["result"] not in ("1-0", "0-1", "1/2-1/2"):
        raise RecordError(f"result {record['result']!r} is not a legal game result")
    if record["termination"] not in ("game-over", "max-plies"):
        raise RecordError(f"termination {record['termination']!r} is not recognized")
    for key in ("moves", "ucis", "fens"):
        if not isinstance(record.get(key), list) or len(record[key]) != record["ply_count"]:
            raise RecordError(f"{key} must be a list of ply_count={record['ply_count']} strings")
    examples = record.get("examples")
    if not isinstance(examples, list) or len(examples) != record["ply_count"]:
        raise RecordError(f"examples must be a list of ply_count={record['ply_count']} records")
    if record["ply_count"] == 0:
        raise RecordError("game recorded zero plies")
    for i, ex in enumerate(examples):
        required = {"board_tensor_b64", "policy_b64", "value"}
        allowed = required | {"policy_masked", "root_value"}
        if not isinstance(ex, dict) or not required <= set(ex) or not set(ex) <= allowed:
            raise RecordError(
                f"examples[{i}] keys must be board_tensor_b64/policy_b64/value"
                " (+optional policy_masked)"
            )
        if "policy_masked" in ex and not isinstance(ex["policy_masked"], bool):
            raise RecordError(f"examples[{i}].policy_masked must be a bool")
        if "root_value" in ex:
            rv = ex["root_value"]
            if not isinstance(rv, (int, float)) or not (-1.0 <= float(rv) <= 1.0):
                raise RecordError(f"examples[{i}].root_value must be in [-1, 1]")
        value = ex["value"]
        # WP3 soft-Z: value targets are capped mixtures of the game result and
        # the root eval, so any finite float in [-1, 1] is valid - the old
        # hard {-1, 0, 1} check quarantined every soft-Z game (silent data loss).
        if not isinstance(value, (int, float)) or not (-1.0 <= float(value) <= 1.0):
            raise RecordError(f"examples[{i}].value must be in [-1, 1], got {value!r}")


def _decode_example_tensors(
    record: dict[str, Any],
) -> list[tuple[np.ndarray, np.ndarray]]:
    """Decode each example's board/policy tensors exactly once."""
    decoded: list[tuple[np.ndarray, np.ndarray]] = []
    for i, ex in enumerate(record["examples"]):
        planes = _b64_decode_f32(
            ex["board_tensor_b64"], (BOARD_PLANES, 8, 8), f"examples[{i}].board_tensor"
        )
        policy = _b64_decode_f32(ex["policy_b64"], (POLICY_MOVES,), f"examples[{i}].policy")
        decoded.append((planes, policy))
    return decoded


def _validate_decoded_tensors(
    record: dict[str, Any], decoded: Sequence[tuple[np.ndarray, np.ndarray]]
) -> None:
    if len(decoded) != len(record["examples"]):
        raise RecordError("decoded tensor count does not match examples")
    for i, (planes, policy) in enumerate(decoded):
        if planes.shape != (BOARD_PLANES, 8, 8):
            raise RecordError(f"examples[{i}].board_tensor has shape {planes.shape}")
        if policy.shape != (POLICY_MOVES,):
            raise RecordError(f"examples[{i}].policy has shape {policy.shape}")
        if not np.isfinite(planes).all():
            raise RecordError(f"examples[{i}].board_tensor has non-finite values")
        if not np.isfinite(policy).all() or float(policy.min()) < 0.0:
            raise RecordError(f"examples[{i}].policy must be finite and non-negative")
        total = float(policy.sum())
        if total > 0.0 and abs(total - 1.0) > 1e-3:
            raise RecordError(
                f"examples[{i}].policy sums to {total}, expected ~1 (or all zeros)"
            )


def validate_game_record(
    record: dict[str, Any],
    *,
    decoded: Sequence[tuple[np.ndarray, np.ndarray]] | None = None,
) -> list[tuple[np.ndarray, np.ndarray]]:
    """Raise RecordError unless ``record`` is a well-formed schema-v1 game.

    Structural + range validation only (shapes, dtypes, value domain,
    list-length agreement): values MAY legitimately differ between backends
    (H6(a) compares schema, not trajectories). Returns the decoded tensors so
    ingestion can reuse them instead of decoding the same base64 twice.
    """
    _validate_record_metadata(record)
    if decoded is None:
        decoded = _decode_example_tensors(record)
    _validate_decoded_tensors(record, decoded)
    return list(decoded)


def decode_game_record(record: dict[str, Any]) -> dict[str, Any]:
    """Validate a parsed record and attach its decoded tensors in place."""
    decoded = validate_game_record(record)
    for ex, (planes, policy) in zip(record["examples"], decoded, strict=True):
        ex["board_tensor"] = planes
        ex["policy"] = policy
        ex.pop("board_tensor_b64", None)
        ex.pop("policy_b64", None)
    return record


def read_game_record_header(path: Path) -> dict[str, Any]:
    """Parse one spool JSONL file without decoding tensor payloads."""
    try:
        text = Path(path).read_text(encoding="utf-8")
        record = json.loads(text)
    except (json.JSONDecodeError, UnicodeDecodeError, RecursionError) as exc:
        raise RecordError(f"invalid JSON in {path}: {exc}") from exc
    if not isinstance(record, dict):
        raise RecordError("record must be a JSON object")
    if record.get("schema") not in SPOOL_SCHEMA_IDS:
        raise RecordError(
            f"unsupported schema {record.get('schema')!r} "
            f"(expected one of {sorted(SPOOL_SCHEMA_IDS)})"
        )
    if not isinstance(record.get("weight_version"), int):
        raise RecordError(
            f"weight_version must be an integer, got {record.get('weight_version')!r}"
        )
    return record


def read_game_record(path: Path) -> dict[str, Any]:
    """Read + validate one spool JSONL file; tensors decoded once to numpy."""
    return decode_game_record(read_game_record_header(path))


# --- spool directory I/O -----------------------------------------------------


_UNSAFE_FILENAME_CHARS = re.compile(r"[^A-Za-z0-9_-]+")


def _safe_filename_component(value: object, fallback: str) -> str:
    """Sanitize one filename component (no separators / '..' / dots)."""
    text = _UNSAFE_FILENAME_CHARS.sub("_", str(value)).strip("_-")
    if not text or text in (".", ".."):
        return fallback
    return text[:64]


def _safe_weight_version_component(value: object) -> str:
    """Weight version as a safe, parseable decimal filename component."""
    if isinstance(value, bool):
        return "0"
    try:
        version = int(value)  # type: ignore[arg-type]
    except (TypeError, ValueError, OverflowError):
        return "0"
    if version < 0:
        return "0"
    return str(version)[:18]


def write_game_record(spool_dir: Path | str, record: dict[str, Any]) -> Path:
    """Write ONE game record as ``<spool>/inbox/<name>.jsonl`` - atomically.

    Temp file in the SAME directory (rename within one volume is atomic on
    Windows and POSIX), then ``os.replace``. Workers never truncate an inbox
    file in place, so the trainer can never observe a partial game.
    """
    inbox = Path(spool_dir) / INBOX_DIRNAME
    inbox.mkdir(parents=True, exist_ok=True)
    worker_component = _safe_filename_component(record.get("worker_id", "w"), "w")
    version_component = _safe_weight_version_component(record.get("weight_version", 0))
    name = f"game-{worker_component}-{version_component}-{uuid.uuid4().hex}.jsonl"
    final = inbox / name
    tmp = inbox / f".tmp-{uuid.uuid4().hex}"
    try:
        with open(tmp, "w", encoding="utf-8") as handle:
            json.dump(record, handle)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(tmp, final)
        fsync_directory(inbox)
    finally:
        with contextlib.suppress(OSError):
            tmp.unlink(missing_ok=True)
    return final


def record_to_buffer_examples(record: dict[str, Any]) -> list[dict[str, Any]]:
    """Spool record -> the exact ``TrainingBuffer.add`` payload shape.

    Mirrors the python self-play path (pipeline.py): board tensor, policy,
    value, and the PCR policy mask. Dropping the mask here would silently
    re-enable policy training on value-only rows.
    """
    return [
        {
            "board_tensor": ex["board_tensor"],
            "policy": ex["policy"],
            "value": ex["value"],
            "policy_mask": 0.0 if ex.get("policy_masked") else 1.0,
        }
        for ex in record["examples"]
    ]


def record_to_selfplay_result(record: dict[str, Any], tb: Any = None) -> SelfPlayResult:
    """Spool record -> a ``SelfPlayResult`` the pipeline consumes unchanged.

    The PGN is rendered from the recorded SANs (python-chess importer, with
    the FEN header when the game starts from a sampled opening).
    """
    import chess

    from .selfplay import SelfPlayResult, TrainingExample

    game = chess.pgn.Game()
    if record["opening_fen"] != chess.STARTING_FEN:
        game.headers["FEN"] = record["opening_fen"]
        game.headers["SetUp"] = "1"
    replay = chess.Board(record["opening_fen"])
    node = game
    tb_values: list[float | None] = []
    use_tb = tb is not None and getattr(tb, "enabled", False)
    for san in record["moves"]:
        move = replay.parse_san(san)
        node = node.add_variation(move)
        tb_values.append(tb.value_for(replay) if use_tb else None)
        replay.push(move)
    game.headers["Result"] = record["result"]
    pgn = str(
        game.accept(chess.pgn.StringExporter(headers=True, variations=False, comments=False))
    )
    raw_opponent = record.get("opponent")
    if isinstance(raw_opponent, str) and raw_opponent:
        opponent: str | None = raw_opponent
    elif record.get("worker_id") == "sf":
        opponent = "stockfish"
    else:
        opponent = None
    return SelfPlayResult(
        # TrainingExample objects - the exact thing the python self-play
        # path returns, so pipeline.py's buffer.add loop is untouched.
        examples=[
            TrainingExample(
                planes=ex["board_tensor"],
                policy=ex["policy"],
                value=(
                    tb_values[i]
                    if i < len(tb_values) and tb_values[i] is not None
                    else ex["value"]
                ),
                policy_mask=0.0 if ex.get("policy_masked") else 1.0,
            )
            for i, ex in enumerate(record["examples"])
        ],
        moves=list(record["moves"]),
        pgn=pgn,
        result=record["result"],
        ply_count=int(record["ply_count"]),
        opponent=opponent,
        opening_fen=str(record["opening_fen"]),
        termination=str(record["termination"]),
    )


def _game_weight_version(path: Path) -> int | None:
    """Weight version parsed from ``game-<worker>-<wv>-<hash>.jsonl``.

    Worker ids may contain ``-``; the version is the second-to-last field.
    """
    parts = path.stem.split("-")
    if len(parts) >= 4 and parts[-2].isdigit():
        return int(parts[-2])
    if len(parts) == 3 and parts[2].isdigit():
        return int(parts[2])
    return None


def _is_below_version(path: Path, min_weight_version: int | None) -> bool:
    if min_weight_version is None:
        return False
    version = _game_weight_version(path)
    return version is not None and version < min_weight_version


def purge_stale_games(
    spool_dir: Path | str,
    min_weight_version: int,
    high_water: int = 512,
    batch: int = 256,
) -> int:
    """Delete UNCLAIMED games below ``min_weight_version``, only under pressure.

    Staleness does not need deletion to be safe any more - ``collect_from_spool``
    never reads a game below the horizon - so deletion is purely a disk
    high-water mechanism: nothing happens until the inbox exceeds ``high_water``
    files, then up to ``batch`` stale games are dropped. This keeps a fast
    trainer from shredding live fleet output (in-flight games carry the
    previous model's version tag).
    """
    inbox = Path(spool_dir) / INBOX_DIRNAME
    if not inbox.is_dir():
        return 0
    files = [p for p in inbox.glob("game-*.jsonl") if p.is_file()]
    if len(files) <= high_water:
        return 0
    purged = 0
    for path in files:
        if purged >= batch:
            break
        if _is_below_version(path, min_weight_version):
            with contextlib.suppress(OSError):
                path.unlink()
                purged += 1
    if purged:
        log.info(
            "[RUST-SPOOL] purged %d stale games (weight_version < %d)",
            purged,
            min_weight_version,
        )
    return purged


def prune_processed_games(
    spool_dir: Path | str,
    keep: int = 20_000,
    keep_hours: float = 48.0,
    max_bytes: int = 100_000_000_000,
) -> int:
    """Bound the disk footprint of ``inbox/processed`` (retention).

    Claimed games are kept only for replay/debugging, but at GPU-speed self-play
    (~500 games/hr x ~5 MB) an unpruned archive grows ~60 GB/day. Keep the newest
    ``keep`` files OR anything younger than ``keep_hours``, whichever is more
    generous, and delete the rest.

    TRN-008 adds a hard byte ceiling. Count/time retention alone can still fill
    the system drive when every file is recent (the 2026-12 audit found a
    ~123 GB processed tree). When ``max_bytes > 0`` is exceeded, the oldest
    files are removed even if they are inside the count/time windows. The
    policy is oldest-first so a recent file does not protect older files, and
    it never touches ``claimed/`` or ``rejected/``.
    """
    processed = Path(spool_dir) / INBOX_DIRNAME / PROCESSED_DIRNAME
    if not processed.is_dir():
        return 0
    files: list[tuple[Path, float, int]] = []
    for path in processed.glob("game-*.jsonl"):
        try:
            stat = path.stat()
        except OSError:
            continue  # disappeared while another pruner/consumer was working
        files.append((path, stat.st_mtime, stat.st_size))
    if not files:
        return 0
    total_bytes = sum(size for _, _, size in files)
    byte_cap = max_bytes if max_bytes > 0 else None
    if len(files) <= keep and (byte_cap is None or total_bytes <= byte_cap):
        return 0
    cutoff = time.time() - keep_hours * 3600.0
    # Oldest-first: recent files must not protect older ones, and a byte-cap
    # overflow must be able to reach the protected newest-count window too.
    files.sort(key=lambda item: item[1])
    removed = 0
    freed = 0
    remaining = len(files)
    for index, (path, mtime, size) in enumerate(files):
        over_count = remaining > keep
        over_bytes = byte_cap is not None and total_bytes > byte_cap
        if not over_count and not over_bytes:
            break
        protected_by_count = index >= len(files) - keep
        if protected_by_count and not over_bytes:
            continue
        if mtime >= cutoff and not over_bytes:
            continue
        with contextlib.suppress(OSError):
            path.unlink()
            removed += 1
            freed += size
            remaining -= 1
            total_bytes -= size
    if removed:
        log.info(
            "[RUST-SPOOL] pruned %d processed games (%.1f GB), kept %d / %.1f GB",
            removed,
            freed / 1e9,
            remaining,
            total_bytes / 1e9,
        )
    return removed


def prune_exported_models(onnx_dir: Path | str, keep: int = 60) -> int:
    """Delete old ``model-<v>.onnx`` exports, keeping the newest ``keep``.

    One export per iteration and never pruned: 944 files / 14.6 GB on
    2026-11-28. Workers only ever load the version named by ``latest.json``, so
    older exports are dead weight (keep a window for A/B and debugging).
    """
    directory = Path(onnx_dir)
    if not directory.is_dir():
        return 0
    models: list[tuple[int, Path]] = []
    for path in directory.glob("model-*.onnx"):
        parts = path.stem.split("-")
        if len(parts) == 2 and parts[1].isdigit():
            models.append((int(parts[1]), path))
    if len(models) <= keep:
        return 0
    models.sort(key=lambda item: item[0])
    keep_path = None
    try:
        pointer = read_model_pointer(directory)
        keep_path = pointer.path if pointer is not None else None
    except ModelPointerError:
        keep_path = None
    removed = 0
    for _version, path in models[:-keep]:
        if keep_path is not None and path.resolve() == keep_path.resolve():
            continue
        with contextlib.suppress(OSError):
            path.unlink()
            removed += 1
    if removed:
        log.info("[RUST-EXPORT] pruned %d old ONNX exports (kept newest %d)", removed, keep)
    return removed


def claim_names(records: list[dict[str, Any]]) -> list[str]:
    """Claim filenames carried by records returned from :func:`collect_from_spool`."""
    return [str(r[CLAIM_KEY]) for r in records if isinstance(r.get(CLAIM_KEY), str)]


def ack_spool_claims_status(
    spool_dir: Path | str, names: list[str]
) -> tuple[int, list[str]]:
    """Move committed claims ``claimed/ -> processed/`` after a durable save.

    Returns ``(moved, failed_names)``. Missing files are treated as already
    acknowledged (recovered or moved by a prior attempt). A failed move stays
    in ``failed_names`` so the caller can retry it on the next durable save
    instead of silently losing track of a game that was already trained on.
    """
    if not names:
        return 0, []
    claimed = Path(spool_dir) / INBOX_DIRNAME / CLAIMED_DIRNAME
    processed = Path(spool_dir) / INBOX_DIRNAME / PROCESSED_DIRNAME
    try:
        processed.mkdir(parents=True, exist_ok=True)
    except OSError as exc:
        log.error("[RUST-SPOOL] cannot create processed dir: %s", exc)
        return 0, list(names)
    moved = 0
    failed: list[str] = []
    for name in names:
        src = claimed / name
        if not src.is_file():
            continue
        try:
            os.replace(src, processed / name)
        except OSError as exc:
            log.warning("[RUST-SPOOL] could not acknowledge %s: %s", name, exc)
            failed.append(name)
            continue
        moved += 1
    if moved:
        log.info("[RUST-SPOOL] acknowledged %d claimed game(s)", moved)
    return moved, failed


def ack_spool_claims(spool_dir: Path | str, names: list[str]) -> int:
    """Compatibility wrapper returning only the acknowledged count."""
    return ack_spool_claims_status(spool_dir, names)[0]


def reject_spool_claims_status(
    spool_dir: Path | str, names: list[str]
) -> tuple[int, list[str]]:
    """Move poison claims ``claimed/ -> rejected/``; report failed names."""
    if not names:
        return 0, []
    claimed = Path(spool_dir) / INBOX_DIRNAME / CLAIMED_DIRNAME
    rejected = Path(spool_dir) / INBOX_DIRNAME / REJECTED_DIRNAME
    try:
        rejected.mkdir(parents=True, exist_ok=True)
    except OSError as exc:
        log.error("[RUST-SPOOL] cannot create rejected dir: %s", exc)
        return 0, list(names)
    moved = 0
    failed: list[str] = []
    for name in names:
        src = claimed / name
        if not src.is_file():
            continue
        try:
            os.replace(src, rejected / name)
        except OSError as exc:
            log.warning("[RUST-SPOOL] could not quarantine %s: %s", name, exc)
            failed.append(name)
            continue
        moved += 1
    if moved:
        log.warning("[RUST-SPOOL] quarantined %d unconvertible claim(s)", moved)
    if failed:
        log.error(
            "[RUST-SPOOL] %d claim(s) left in claimed/ after quarantine failure",
            len(failed),
        )
    return moved, failed


def reject_spool_claims(spool_dir: Path | str, names: list[str]) -> int:
    """Compatibility wrapper returning only the quarantined count."""
    return reject_spool_claims_status(spool_dir, names)[0]


def recover_spool_claims_status(
    spool_dir: Path | str, committed_names: list[str] | tuple[str, ...] = ()
) -> tuple[int, int, list[str]]:
    """Reconcile ``claimed/`` at startup; report failed committed names."""
    inbox = Path(spool_dir) / INBOX_DIRNAME
    claimed = inbox / CLAIMED_DIRNAME
    processed = inbox / PROCESSED_DIRNAME
    for directory in (inbox, claimed, processed):
        directory.mkdir(parents=True, exist_ok=True)
    committed = set(committed_names)
    requeued = 0
    committed_moved = 0
    failed: list[str] = []
    failed_committed: list[str] = []
    for path in claimed.glob("game-*.jsonl"):
        target_dir = processed if path.name in committed else inbox
        try:
            os.replace(path, target_dir / path.name)
        except OSError as exc:
            log.warning("[RUST-SPOOL] claim recovery could not move %s: %s", path.name, exc)
            failed.append(path.name)
            if target_dir is processed:
                failed_committed.append(path.name)
            continue
        if target_dir is inbox:
            requeued += 1
        else:
            committed_moved += 1
    if requeued or committed_moved:
        log.info(
            "[RUST-SPOOL] claim recovery: %d re-queued, %d committed",
            requeued,
            committed_moved,
        )
    if failed:
        log.error(
            "[RUST-SPOOL] %d claim(s) stayed in claimed/ for retry on next startup",
            len(failed),
        )
    return requeued, committed_moved, failed_committed


def recover_spool_claims(
    spool_dir: Path | str, committed_names: list[str] | tuple[str, ...] = ()
) -> tuple[int, int]:
    """Compatibility wrapper returning only (requeued, committed) counts."""
    requeued, committed_moved, _failed = recover_spool_claims_status(
        spool_dir, committed_names
    )
    return requeued, committed_moved


def collect_from_spool(
    spool_dir: Path | str,
    want: int,
    timeout_s: float = 600.0,
    poll_s: float = 1.0,
    min_weight_version: int | None = None,
    on_poll: Callable[[], None] | None = None,
    on_claim: Callable[[], None] | None = None,
) -> list[dict[str, Any]]:
    """Claim up to ``want`` finished games from the spool, NEWEST FIRST.

    Newest-first keeps training data fresh when workers outproduce the trainer
    (the old mtime-ascending order trained on the oldest backlog). Games whose
    weight version is below ``min_weight_version`` are skipped entirely (never
    read, never claimed) - they are too many policy versions stale to train on.

    TRN-005: each validated record is moved to ``inbox/claimed/`` (not
    ``processed/``) and carries a ``_spool_claim`` filename. The pipeline must
    persist those claim names in its run state, then call
    :func:`ack_spool_claims` after the state is durable. A crash before that
    leaves the claims recoverable via :func:`recover_spool_claims`. Invalid
    records are quarantined into ``inbox/rejected/``.
    """
    inbox = Path(spool_dir) / INBOX_DIRNAME
    claimed = inbox / CLAIMED_DIRNAME
    rejected = inbox / REJECTED_DIRNAME
    for d in (inbox, claimed, rejected):
        d.mkdir(parents=True, exist_ok=True)

    games: list[dict[str, Any]] = []
    deadline = time.monotonic() + timeout_s
    while len(games) < want:
        if on_poll is not None:
            try:
                on_poll()
            except Exception:  # progress hooks are best-effort
                log.debug("spool poll progress hook failed", exc_info=True)
        candidates: list[tuple[Path, float]] = []
        for path in inbox.glob("game-*.jsonl"):
            try:
                if not path.is_file() or _is_below_version(path, min_weight_version):
                    continue
                candidates.append((path, path.stat().st_mtime))
            except OSError:
                continue  # concurrent prune/claim
        candidates = [
            path for path, _mtime in sorted(candidates, key=lambda item: item[1], reverse=True)
        ]
        if not candidates:
            if time.monotonic() >= deadline:
                log.warning(
                    "[RUST-SPOOL] timeout after %.0fs: %d/%d games arrived",
                    timeout_s,
                    len(games),
                    want,
                )
                break
            time.sleep(poll_s)
            continue
        progressed = False
        for path in candidates:
            if len(games) >= want:
                break
            try:
                # Parse once, skip stale payloads by their JSON version, then
                # decode tensors once for validation + ingestion.
                raw = read_game_record_header(path)
                if (
                    min_weight_version is not None
                    and raw["weight_version"] < min_weight_version
                ):
                    continue
                record = decode_game_record(raw)
            except FileNotFoundError:
                # A concurrent purge/claim removed it after the scan.
                continue
            except OSError as exc:
                # Transient read error (Windows sharing/permission): leave the
                # file in the inbox and retry on a later poll instead of
                # permanently quarantining a valid game.
                log.warning(
                    "[RUST-SPOOL] transient read error for %s; will retry: %s",
                    path.name,
                    exc,
                )
                continue
            except (RecordError, RecursionError) as exc:
                log.error("[RUST-SPOOL] rejecting %s: %s", path.name, exc)
                try:
                    os.replace(path, rejected / path.name)
                except OSError as reject_exc:
                    log.warning(
                        "[RUST-SPOOL] could not move rejected %s out of inbox: %s",
                        path.name,
                        reject_exc,
                    )
                else:
                    progressed = True
                continue
            try:
                os.replace(path, claimed / path.name)
            except OSError as exc:
                log.warning("[RUST-SPOOL] could not claim %s: %s", path.name, exc)
                continue
            record[CLAIM_KEY] = path.name
            games.append(record)
            if on_claim is not None:
                try:
                    on_claim()
                except Exception:  # progress hooks are best-effort
                    log.debug("spool claim progress hook failed", exc_info=True)
            progressed = True
        if not progressed and len(games) < want:
            # Stale/misnamed files can remain in the inbox. Do not spin on
            # them; wait for new data or the timeout.
            if time.monotonic() >= deadline:
                break
            time.sleep(poll_s)
    return games

# --- model pointer store (weight versioning + hot-reload) --------------------


@dataclass(frozen=True)
class ModelPointer:
    """One published worker model: file path + hash + trainer version."""

    weight_version: int
    path: Path
    sha256: str
    exported_at: float

    def to_dict(self) -> dict[str, Any]:
        return {
            "weight_version": self.weight_version,
            # File NAME only: an absolute path broke the fleet the moment the
            # repo moved drives (every worker reported "names a missing model
            # file"). Readers resolve it against the models dir.
            "path": self.path.name,
            "sha256": self.sha256,
            "exported_at": self.exported_at,
        }


def _sha256_file(path: Path, chunk: int = 1 << 20) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as fh:
        while block := fh.read(chunk):
            digest.update(block)
    return digest.hexdigest()


def _atomic_write_json(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.parent / f".tmp-{uuid.uuid4().hex}"
    try:
        with open(tmp, "w", encoding="utf-8") as handle:
            json.dump(payload, handle, indent=2)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(tmp, path)
        fsync_directory(path.parent)
    finally:
        with contextlib.suppress(OSError):
            tmp.unlink(missing_ok=True)


def write_model_pointer(
    models_dir: Path | str, onnx_path: Path | str, weight_version: int
) -> ModelPointer:
    """Publish ``latest.json`` for an ALREADY-exported model file (atomic)."""
    models_dir = Path(models_dir)
    onnx_path = Path(onnx_path)
    if not onnx_path.is_file():
        raise ModelPointerError(f"cannot publish pointer: {onnx_path} is missing")
    pointer = ModelPointer(
        weight_version=int(weight_version),
        path=onnx_path.resolve(),
        sha256=_sha256_file(onnx_path),
        exported_at=time.time(),
    )
    _atomic_write_json(models_dir / POINTER_FILENAME, pointer.to_dict())
    return pointer


def read_model_pointer(models_dir: Path | str) -> ModelPointer | None:
    """Read ``latest.json``; None when no model has been published yet."""
    path = Path(models_dir) / POINTER_FILENAME
    if not path.is_file():
        return None
    try:
        # utf-8-sig: PowerShell / editors happily write a BOM, and a BOM turned
        # every worker into "pointer unusable, waiting for the trainer" (a
        # whole fleet idle on one invisible byte).
        data = json.loads(path.read_text(encoding="utf-8-sig"))
        models_root = Path(models_dir).resolve()
        raw_model_path = data["path"]
        if not isinstance(raw_model_path, str) or not raw_model_path:
            raise ModelPointerError(f"corrupt model pointer {path}: path must be a non-empty string")
        model_path = Path(raw_model_path)
        if not model_path.is_absolute():
            # Relative entries (the current format) resolve against the models
            # dir, so a repo/drive move cannot orphan the fleet.
            model_path = models_root / model_path
        model_path = model_path.resolve()
        try:
            model_path.relative_to(models_root)
        except ValueError as exc:
            raise ModelPointerError(
                f"model pointer {path} path escapes models dir: {raw_model_path!r}"
            ) from exc
        return ModelPointer(
            weight_version=int(data["weight_version"]),
            path=model_path,
            sha256=str(data["sha256"]),
            exported_at=float(data.get("exported_at", 0.0)),
        )
    except (json.JSONDecodeError, KeyError, TypeError, ValueError, OSError) as exc:
        raise ModelPointerError(f"corrupt model pointer {path}: {exc}") from exc


def export_model_to_onnx(
    model: Any,
    out_dir: Path | str,
    weight_version: int,
) -> ModelPointer:
    """Export a GambitNet to ``<out_dir>/model-<weight_version>.onnx`` (atomic).

    Writes the model to a temp file, ``os.replace``s it into place (a worker
    reading mid-export sees either the old file or the new one, never a torn
    one), then publishes the pointer. Same opset/IO contract as H1's
    ``scripts/export_onnx.py`` (opset 17, dynamic batch, input/policy/value).
    """
    import torch

    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    final = out_dir / f"model-{int(weight_version)}.onnx"
    tmp = out_dir / f".tmp-model-{int(weight_version)}-{uuid.uuid4().hex}.onnx"
    was_training = model.training
    model.eval()
    try:
        dummy = torch.zeros(1, int(model.config.in_channels), 8, 8)
        torch.onnx.export(
            model,
            dummy,
            str(tmp),
            input_names=["input"],
            output_names=["policy", "value"],
            dynamic_axes={
                "input": {0: "batch"},
                "policy": {0: "batch"},
                "value": {0: "batch"},
            },
            opset_version=17,
            dynamo=False,
        )
        fsync_file(tmp)
        os.replace(tmp, final)
        fsync_directory(out_dir)
    finally:
        with contextlib.suppress(OSError):
            tmp.unlink(missing_ok=True)
        if was_training:
            model.train()
    return write_model_pointer(out_dir, final, weight_version)


class ModelWatcher:
    """Worker-side hot-reload watcher: pointer mtime+size, model hash check.

    ``current()`` is called BETWEEN games only. It re-reads ``latest.json``
    when its (mtime, size) fingerprint changes, then verifies the model
    file's sha256 against the pointer BEFORE adopting the new version - a
    truncated or mismatched file is rejected loudly instead of poisoning a
    game. The adopted pointer is cached until the pointer file changes.
    """

    def __init__(self, models_dir: Path | str) -> None:
        self.models_dir = Path(models_dir)
        self._cached: ModelPointer | None = None
        self._fingerprint: tuple[float, int] | None = None

    def current(self) -> ModelPointer | None:
        pointer_path = self.models_dir / POINTER_FILENAME
        try:
            if not pointer_path.is_file():
                return None
            stat = pointer_path.stat()
        except OSError as exc:
            raise ModelPointerError(f"unreadable model pointer {pointer_path}: {exc}") from exc
        fingerprint = (stat.st_mtime, stat.st_size)
        if self._fingerprint is not None and fingerprint == self._fingerprint:
            return self._cached
        pointer = read_model_pointer(self.models_dir)
        if pointer is None:
            return None
        if not pointer.path.is_file():
            raise ModelPointerError(
                f"pointer v{pointer.weight_version} names a missing model file: {pointer.path}"
            )
        try:
            actual = _sha256_file(pointer.path)
        except OSError as exc:
            raise ModelPointerError(
                f"pointer v{pointer.weight_version} model file is unreadable: "
                f"{pointer.path} ({exc})"
            ) from exc
        if actual != pointer.sha256:
            raise ModelPointerError(
                f"pointer v{pointer.weight_version} hash mismatch on {pointer.path.name}: "
                f"pointer says {pointer.sha256[:12]}..., file is {actual[:12]}..."
            )
        self._fingerprint = fingerprint
        self._cached = pointer
        return pointer