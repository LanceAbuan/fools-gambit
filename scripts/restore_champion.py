"""Restore champion.json from a checkpoint + the trainer's known state.

The pointer was missing after the 2026-11-27 crash cascade (the run's state knew
champion=ckpt-002016-0642 elo=808.8, but runs/<regime>/<run>/champion.json had
been lost), so the play server had nothing to serve. This writes it back in the
exact format `pipeline._save_champion` produces, and advances the immutable
manifest/channel the manifest-first server resolves before legacy pointers.

    python scripts/restore_champion.py \
        --checkpoint runs/scratch/night-v2-2026-12-09d/checkpoints/ckpt-000288-0192.pt
"""

from __future__ import annotations

import argparse
import json
import math
import os
import pathlib
import pickle
import re
import sys
import time
import zipfile

ROOT = pathlib.Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

_STATE_NAME_RE = re.compile(r"^state-(\d+)(?:_(\d+))?(-nobuf)?$")
# Legacy state pickles can be ~1 GB when numpy buffers are pickled inline; cap
# the fallback metadata read so the script never materializes one in memory.
_MAX_LEGACY_PICKLE_BYTES = 16 * 1024 * 1024


def _state_sort_key(path: pathlib.Path) -> tuple[int, int, int, str]:
    match = _STATE_NAME_RE.match(path.stem)
    if match:
        return (
            int(match.group(1)),
            int(match.group(2) or 0),
            1 if match.group(3) else 0,
            path.name,
        )
    return (-1, -1, 0, path.name)


def _state_meta_path(state_path: pathlib.Path) -> pathlib.Path:
    """Plain-JSON sidecar written beside each state by training.resume."""
    return state_path.with_name(state_path.name + ".meta.json")


class _Placeholder:
    """Inert stand-in for non-metadata pickle objects (tensors, numpy arrays)."""

    def __new__(cls, *args, **kwargs):
        return super().__new__(cls)

    def __init__(self, *args, **kwargs):
        pass

    def __setstate__(self, state):
        pass


def _restricted_pickle_load(data: bytes) -> object:
    """Unpickle torch archive metadata without executing arbitrary globals.

    Only plain builtin/collections containers survive; torch tensor/optimizer
    rebuilds and numpy RNG objects become inert placeholders. The state dict's
    rating keys (strings/floats/dicts) remain readable even though real state
    files contain numpy_rng_state/play_rng_state objects that weights_only=True
    rejects.
    """
    import collections
    import io

    allowed = {
        ("collections", "OrderedDict"): collections.OrderedDict,
        ("builtins", "set"): set,
        ("builtins", "frozenset"): frozenset,
        ("builtins", "slice"): slice,
        ("builtins", "complex"): complex,
        ("builtins", "bytearray"): bytearray,
        ("builtins", "bytes"): bytes,
        ("builtins", "str"): str,
        ("builtins", "int"): int,
        ("builtins", "float"): float,
        ("builtins", "bool"): bool,
        ("builtins", "tuple"): tuple,
        ("builtins", "list"): list,
        ("builtins", "dict"): dict,
    }

    class _SafeUnpickler(pickle.Unpickler):
        def find_class(self, module: str, name: str):
            return allowed.get((module, name), _Placeholder)

        def persistent_load(self, pid):
            return _Placeholder()

    return _SafeUnpickler(io.BytesIO(data)).load()


def _load_state_metadata(state_path: pathlib.Path) -> dict[str, object] | None:
    """Read plain rating metadata via the sidecar, else bounded zip fallback.

    States written before the round-9 .meta.json sidecar lack one; reading
    their data.pkl with archive.read() can allocate ~1 GB. Only small legacy
    pickles are parsed (with a hard decompressed-byte cap); oversized legacy
    states are skipped cleanly so provenance must come from the ledger or
    explicit rating flags.
    """
    meta_path = _state_meta_path(state_path)
    try:
        sidecar = json.loads(meta_path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        sidecar = None
    if isinstance(sidecar, dict):
        return sidecar
    try:
        with zipfile.ZipFile(state_path) as archive:
            pickle_name = next(
                (
                    name
                    for name in archive.namelist()
                    if name == "data.pkl" or name.endswith("/data.pkl")
                ),
                None,
            )
            if pickle_name is None:
                return None
            info = archive.getinfo(pickle_name)
            if info.file_size > _MAX_LEGACY_PICKLE_BYTES:
                print(
                    f"warning: state sidecar missing and legacy pickle "
                    f"{pickle_name} in {state_path.name} is too large "
                    f"({info.file_size} bytes > {_MAX_LEGACY_PICKLE_BYTES}); "
                    "skipping legacy metadata extraction",
                    file=sys.stderr,
                )
                return None
            with archive.open(info) as handle:
                data = handle.read(_MAX_LEGACY_PICKLE_BYTES + 1)
            if len(data) > _MAX_LEGACY_PICKLE_BYTES:
                print(
                    f"warning: legacy pickle {pickle_name} in {state_path.name} "
                    f"exceeds {_MAX_LEGACY_PICKLE_BYTES} bytes; skipping",
                    file=sys.stderr,
                )
                return None
            payload = _restricted_pickle_load(data)
    except Exception:  # noqa: BLE001 - unreadable state is skipped with warning below
        return None
    return payload if isinstance(payload, dict) else None


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument(
        "--run-root",
        default=None,
        help="directory holding champion.json; default = the REGIME dir derived "
             "from the checkpoint path (runs/<regime>), which is where the trainer "
             "writes it and where server/model_server.py scans",
    )
    parser.add_argument(
        "--elo",
        type=float,
        default=None,
        help="explicit champion Elo (supply together with --glicko-r/--glicko-rd; "
             "default derives from the arena ledger / run state)",
    )
    parser.add_argument(
        "--glicko-r",
        type=float,
        default=None,
        help="explicit Glicko rating (supply together with --elo/--glicko-rd)",
    )
    parser.add_argument(
        "--glicko-rd",
        type=float,
        default=None,
        help="explicit Glicko RD (supply together with --elo/--glicko-r)",
    )
    parser.add_argument(
        "--glicko-sigma",
        type=float,
        default=None,
        help="optional explicit Glicko volatility sigma (with --elo/--glicko-r/--glicko-rd)",
    )
    parser.add_argument("--run-id", default="night-v2-2026-12-09d")
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()

    import torch

    from training.glicko import DEFAULT_SIGMA
    from training.model import ModelConfig

    ckpt = pathlib.Path(args.checkpoint).resolve()
    if not ckpt.is_file():
        print(f"checkpoint not found: {ckpt}", file=sys.stderr)
        return 1
    data = torch.load(ckpt, map_location="cpu", weights_only=True)
    config = ModelConfig.from_dict(data["config"])
    tag = ckpt.stem

    explicit = [args.elo, args.glicko_r, args.glicko_rd]
    if any(value is not None for value in explicit) and not all(
        value is not None for value in explicit
    ):
        print(
            "--elo, --glicko-r and --glicko-rd must be supplied together",
            file=sys.stderr,
        )
        return 1
    elo: float | None = None
    glicko_r: float | None = None
    glicko_rd: float | None = None
    glicko_sigma: float | None = None
    if all(value is not None for value in explicit):
        elo = float(args.elo)
        glicko_r = float(args.glicko_r)
        glicko_rd = float(args.glicko_rd)
        glicko_sigma = (
            float(args.glicko_sigma)
            if args.glicko_sigma is not None
            else float(DEFAULT_SIGMA)
        )
    else:
        # Probe legacy path: no fabricated defaults; derive provenance from
        # the ledger replay (or the run's safe-loaded state metadata).
        try:
            from training.ledger import ArenaLedger, recompute_elos, recompute_glickos

            rows = ArenaLedger(ROOT / "data" / "arena.jsonl").read()
            elo_map = recompute_elos(rows)
            glicko_map = recompute_glickos(rows)
            if tag in elo_map:
                elo = float(elo_map[tag])
            if tag in glicko_map:
                rating = glicko_map[tag]
                glicko_r = float(rating.r)
                glicko_rd = float(rating.rd)
                sigma_value = getattr(rating, "sigma", None)
                if sigma_value is not None:
                    try:
                        float_sigma = float(sigma_value)
                        if math.isfinite(float_sigma):
                            glicko_sigma = float_sigma
                    except (TypeError, ValueError):
                        pass
        except Exception as exc:  # noqa: BLE001 - fall back / report cleanly
            print(f"warning: ledger rating derivation failed: {exc}", file=sys.stderr)
        if elo is None or glicko_r is None or glicko_rd is None:
            state_dir = ckpt.parents[1] / "state" if len(ckpt.parents) > 1 else None
            state_files = (
                [p for p in state_dir.glob("state-*.pt") if p.is_file()]
                if state_dir is not None and state_dir.is_dir()
                else []
            )
            states = sorted(state_files, key=_state_sort_key)
            for state_path in reversed(states):
                try:
                    metadata = _load_state_metadata(state_path)
                except Exception as exc:  # noqa: BLE001 - report and try older
                    print(
                        f"warning: could not read state metadata {state_path.name}: {exc}",
                        file=sys.stderr,
                    )
                    continue
                if not isinstance(metadata, dict):
                    continue
                if str(metadata.get("champion_tag") or "") != tag:
                    continue
                raw_elo = metadata.get("champion_elo")
                if raw_elo is not None and elo is None:
                    try:
                        candidate_elo = float(raw_elo)
                    except (TypeError, ValueError):
                        candidate_elo = math.nan
                    if math.isfinite(candidate_elo):
                        elo = candidate_elo
                glicko_data = metadata.get("champion_glicko")
                if isinstance(glicko_data, dict):
                    try:
                        r_value = float(glicko_data["r"])
                        rd_value = float(glicko_data["rd"])
                    except (KeyError, TypeError, ValueError):
                        r_value = rd_value = math.nan
                    if math.isfinite(r_value) and math.isfinite(rd_value):
                        if glicko_r is None:
                            glicko_r = r_value
                        if glicko_rd is None:
                            glicko_rd = rd_value
                    raw_sigma = glicko_data.get("sigma")
                    if raw_sigma is not None and glicko_sigma is None:
                        try:
                            sigma_value = float(raw_sigma)
                        except (TypeError, ValueError):
                            sigma_value = math.nan
                        if math.isfinite(sigma_value):
                            glicko_sigma = sigma_value
                if elo is not None and glicko_r is not None and glicko_rd is not None:
                    break
    if elo is None or glicko_r is None or glicko_rd is None:
        print(
            "could not derive Elo/Glicko provenance from ledger/state for "
            f"{tag}; pass explicit --elo --glicko-r --glicko-rd",
            file=sys.stderr,
        )
        return 1
    if args.glicko_sigma is not None:
        glicko_sigma = float(args.glicko_sigma)
    if glicko_sigma is None:
        glicko_sigma = float(DEFAULT_SIGMA)
    if not all(
        math.isfinite(value) for value in (elo, glicko_r, glicko_rd, glicko_sigma)
    ):
        print("rating inputs must be finite", file=sys.stderr)
        return 1
    if glicko_r <= 0 or glicko_rd <= 0 or glicko_sigma <= 0:
        print("glicko rating, RD and sigma must be positive", file=sys.stderr)
        return 1
    payload = {
        "tag": tag,
        "checkpoint_path": str(ckpt),
        "elo": float(elo),
        "glicko": {
            "r": float(glicko_r),
            "rd": float(glicko_rd),
            "sigma": float(glicko_sigma),
        },
        "run_id": args.run_id,
        "model_config": config.to_dict(),
        "updated_at": time.time(),
    }
    target_dir = (
        pathlib.Path(args.run_root)
        if args.run_root
        # runs/<regime>/<run-id>/checkpoints/x.pt -> runs/<regime>
        else ckpt.parents[2]
    )
    target = target_dir / "champion.json"
    print(json.dumps(payload, indent=2))
    if args.dry_run:
        print(f"[champion] dry run; would write {target}")
        return 0
    target.parent.mkdir(parents=True, exist_ok=True)
    # Atomic: a torn champion.json disables the served model (it vanished once
    # already and had to be hand-restored).
    tmp = target.with_suffix(".json.tmp")
    tmp.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    os.replace(tmp, target)
    # Advance the immutable manifest/channel too (server resolves channels
    # first); without this the previous manifest model keeps serving. Matches
    # pipeline._save_champion's publication parameters and is best-effort.
    try:
        from training.engine.publishing import (
            default_artifacts_root,
            default_channel,
            publish_champion_manifest_best_effort,
        )

        published = publish_champion_manifest_best_effort(
            default_artifacts_root(),
            ckpt,
            tag=tag,
            elo=payload["elo"],
            regime=target_dir.name,
            run_id=args.run_id,
            model_config=config.to_dict(),
            glicko=payload["glicko"],
            generation=None,
            channel=default_channel(),
        )
        if published:
            print(f"[champion] published manifest {published[:12]} to channel "
                  f"{default_channel()}")
        else:
            print("[champion] warning: manifest channel publication skipped; "
                  "legacy champion.json written", file=sys.stderr)
    except Exception as exc:  # noqa: BLE001 - manifest publication is additive
        print(f"[champion] warning: manifest publication skipped: {exc}", file=sys.stderr)
    print(f"[champion] wrote {target} -> {tag}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
