"""Frozen evaluation set: a stable, comparable progress metric.

The per-iteration `[METRICS]` line samples a random batch from the LIVE replay
buffer, so its distribution shifts every iteration - which is why `policy_ce`
swings 0.8 -> 3.7 without the model changing quality. This module freezes a set
of positions ONCE (from the replay buffer at freeze time) and scores every
checkpoint against exactly the same tensors, so the numbers are comparable
across iterations and across lineages.

It also replaces brittle argmax accuracy (research A88) with proper scoring
rules:
  * `policy_ce`     - cross-entropy against the frozen policy targets (nats)
  * `policy_top1`   - agreement with the target's argmax (kept, but only as a
                      coarse secondary signal)
  * `value_ce`      - cross-entropy against the frozen WDL target
  * `value_brier`   - Brier score over the WDL probabilities (lower is better)
  * `mean_p_true`   - mean probability the model assigns to the true outcome
  * `score_mae`     - |E[score] - actual score| averaged, score = P(win)+0.5P(draw)

Usage (build once per run, then it is scored automatically each iteration):

    python -m training.eval_set build --run-root runs/scratch/night-v2-2026-12-09d \
        --out runs/scratch/night-v2-2026-12-09d/eval_set.npz --count 2048
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import pathlib
import time
from collections.abc import Iterable, Mapping
from typing import Any

import numpy as np

from .value_targets import wdl_distributions

EVAL_SET_FILENAME = "eval_set.npz"
EVAL_SET_MANIFEST_SUFFIX = ".manifest.json"
EVAL_SET_MANIFEST_VERSION = 1
PLANES_SHAPE = (104, 8, 8)
POLICY_SIZE = 4672


def eval_set_manifest_path(path: pathlib.Path | str) -> pathlib.Path:
    """Sidecar provenance manifest path for an eval-set npz."""
    out = pathlib.Path(path)
    return out.with_name(out.name + EVAL_SET_MANIFEST_SUFFIX)


def _file_sha256(path: pathlib.Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        while block := handle.read(1 << 20):
            digest.update(block)
    return digest.hexdigest()


def load_eval_set_manifest(path: pathlib.Path | str) -> dict[str, Any] | None:
    """Read the sidecar provenance manifest.

    Returns None only when the sidecar is genuinely absent (legacy set without
    provenance). A present-but-unreadable/corrupt/non-object sidecar raises
    ValueError so it can never silently disable manifest hash verification.
    """
    manifest_path = eval_set_manifest_path(path)
    if not manifest_path.exists():
        return None
    try:
        text = manifest_path.read_text(encoding="utf-8")
    except FileNotFoundError:
        return None
    except OSError as exc:
        raise ValueError(f"eval set manifest unreadable for {path}: {exc}") from exc
    try:
        data = json.loads(text)
    except (ValueError, RecursionError) as exc:
        raise ValueError(f"eval set manifest invalid JSON for {path}: {exc}") from exc
    if not isinstance(data, dict):
        raise ValueError(  # noqa: TRY004 - loader error contract is ValueError
            f"eval set manifest for {path} must be a JSON object, got {type(data).__name__}"
        )
    return data


def verify_eval_set_file(path: pathlib.Path | str) -> None:
    """Verify a set against its sidecar manifest when one is present.

    Legacy sets without a sidecar remain readable; a present manifest whose
    sha256 does not match the file is rejected as corrupted/tampered.
    """
    manifest = load_eval_set_manifest(path)
    if manifest is None:
        return
    expected = manifest.get("sha256")
    if not isinstance(expected, str) or not expected:
        raise ValueError(f"eval set manifest missing sha256 for {path}")
    if _file_sha256(pathlib.Path(path)) != expected:
        raise ValueError(f"eval set sha256 mismatch for {path}")


def _example_to_arrays(
    example: dict[str, Any],
) -> tuple[np.ndarray, np.ndarray, float, float]:
    raw_planes = np.asarray(example["board_tensor"])
    if raw_planes.ndim != 3 or raw_planes.shape[1:] != (8, 8):
        raise ValueError(f"plane shape {raw_planes.shape} is not (channels, 8, 8)")
    if raw_planes.shape[0] not in (29, 104):
        raise ValueError(f"unsupported encoder plane count {raw_planes.shape[0]}")
    # v2 repetition planes contain 1/3 and 2/3 (not fp16-exact); persist them
    # at fp32 just like resume state. v1 binary planes stay compact fp16.
    plane_dtype = np.float32 if raw_planes.shape[0] == 104 else np.float16
    planes = raw_planes.astype(plane_dtype, copy=False)
    policy = np.asarray(example["policy"], dtype=np.float16)
    if policy.shape != (POLICY_SIZE,):
        raise ValueError(f"policy shape {policy.shape} != ({POLICY_SIZE},)")
    # PCR fast rows carry an all-zero policy and mask 0.0: they must not
    # contribute to policy CE/top-1 denominators. Spool records name the flag
    # `policy_masked` (bool) rather than the buffer's numeric `policy_mask`.
    raw_mask = example.get("policy_mask")
    if raw_mask is None and "policy_masked" in example:
        raw_mask = 0.0 if example.get("policy_masked") else 1.0
    mask = float(1.0 if raw_mask is None else raw_mask)
    return planes, policy, float(example["value"]), mask


def build_eval_set(
    examples: Iterable[dict[str, Any]],
    out_path: pathlib.Path | str,
    count: int = 2048,
    seed: int = 0,
    *,
    metadata: Mapping[str, object] | None = None,
) -> pathlib.Path:
    """Freeze up to ``count`` examples (evenly strided, seeded) into an npz.

    A sidecar ``<file>.manifest.json`` records the content hash, sample
    shape/class balance, seed, and caller provenance so a frozen set can be
    audited and its identity compared across runs.
    """
    pool = list(examples)
    if not pool:
        raise ValueError("cannot build an eval set from zero examples")
    rng = np.random.default_rng(seed)
    if len(pool) > count:
        # Even stride keeps the whole training window represented instead of
        # whatever happens to sit at one end of the deque.
        stride = len(pool) / count
        picked = [pool[int(i * stride)] for i in range(count)]
        rng.shuffle(picked)
        pool = picked

    rows = [_example_to_arrays(ex) for ex in pool]
    planes = np.stack([row[0] for row in rows])
    policies = np.stack([row[1] for row in rows])
    values = np.array([row[2] for row in rows], dtype=np.float32)
    policy_masks = np.array([row[3] for row in rows], dtype=np.float32)

    out = pathlib.Path(out_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    tmp_npz = out.with_name(f".{out.name}.{os.getpid()}.tmp")
    try:
        with tmp_npz.open("wb") as handle:
            np.savez_compressed(
                handle,
                planes=planes,
                policies=policies,
                values=values,
                policy_masks=policy_masks,
            )
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(tmp_npz, out)
    finally:
        tmp_npz.unlink(missing_ok=True)
    manifest: dict[str, Any] = {
        "schema_version": EVAL_SET_MANIFEST_VERSION,
        "file": out.name,
        "sha256": _file_sha256(out),
        "created_at": time.time(),
        "seed": int(seed),
        "requested_count": int(count),
        "count": int(values.shape[0]),
        "planes_shape": [int(dim) for dim in planes.shape],
        "policy_size": int(policies.shape[1]),
        "policy_masked_rows": int((policy_masks == 0.0).sum()),
        "value_min": float(values.min()),
        "value_max": float(values.max()),
        "value_class_counts": {
            "win": int((values > 0.0).sum()),
            "draw": int((values == 0.0).sum()),
            "loss": int((values < 0.0).sum()),
        },
    }
    if metadata:
        manifest["provenance"] = dict(metadata)
    manifest_path = eval_set_manifest_path(out)
    tmp_path = manifest_path.with_name(manifest_path.name + ".tmp")
    try:
        tmp_path.write_text(
            json.dumps(manifest, indent=2, sort_keys=True, default=str) + "\n",
            encoding="utf-8",
        )
        os.replace(tmp_path, manifest_path)
    finally:
        tmp_path.unlink(missing_ok=True)
    return out


def load_eval_set(path: pathlib.Path | str) -> dict[str, np.ndarray]:
    # Verify the sidecar manifest BEFORE returning tensors: direct callers
    # (CLI score, tests) used to bypass the pipeline's cached-loader check.
    verify_eval_set_file(path)
    with np.load(path) as npz:
        planes = npz["planes"].astype(np.float32)
        policies = npz["policies"].astype(np.float32)
        values = npz["values"].astype(np.float32)
        if "policy_masks" in npz:
            policy_masks = npz["policy_masks"].astype(np.float32)
        else:
            # Legacy eval sets predate PCR masks; every row was a full target.
            policy_masks = np.ones((values.shape[0],), dtype=np.float32)
        return {
            "planes": planes,
            "policies": policies,
            "values": values,
            "policy_masks": policy_masks,
        }


def score(
    model: Any,
    data: dict[str, np.ndarray],
    device: Any,
    *,
    batch: int = 256,
    value_head: str = "wdl",
) -> dict[str, float]:
    """Score ``model`` against a frozen eval set; lower CE/Brier is better."""
    import torch

    planes = torch.from_numpy(data["planes"])
    policies = torch.from_numpy(data["policies"])
    values = torch.from_numpy(data["values"])
    masks = torch.from_numpy(
        data.get("policy_masks", np.ones((values.shape[0],), dtype=np.float32))
    )

    was_training = model.training
    model.eval()
    total = planes.shape[0]
    policy_ce = 0.0
    policy_top1 = 0.0
    policy_n = 0.0
    value_ce = 0.0
    value_brier = 0.0
    mean_p_true = 0.0
    score_mae = 0.0
    with torch.no_grad():
        for start in range(0, total, batch):
            sl = slice(start, min(start + batch, total))
            p_batch = planes[sl].to(device)
            t_batch = policies[sl].to(device)
            v_batch = values[sl].to(device)
            m_batch = masks[sl].to(device)
            out_p, out_v = model(p_batch)
            log_p = torch.log_softmax(out_p, dim=-1)

            # PCR fast rows carry an all-zero policy and mask 0.0. They train
            # the value head only and must not dilute policy metrics.
            per_row_ce = -(t_batch * log_p).sum(dim=-1)
            per_row_top1 = (out_p.argmax(dim=-1) == t_batch.argmax(dim=-1)).float()
            policy_ce += float((per_row_ce * m_batch).sum().item())
            policy_top1 += float((per_row_top1 * m_batch).sum().item())
            policy_n += float(m_batch.sum().item())

            if value_head == "wdl":
                # VALUE CLASS ORDER IS 0=win, 1=draw, 2=loss. Continuous
                # values use the same soft distribution as training; exact
                # terminal values are one-hot.
                target = wdl_distributions(v_batch).to(device)
                log_v = torch.log_softmax(out_v, dim=-1)
                probs = log_v.exp()
                value_ce += float(-(target * log_v).sum(dim=-1).sum().item())
                value_brier += float(((probs - target) ** 2).sum(dim=-1).sum().item())
                mean_p_true += float((probs * target).sum(dim=-1).sum().item())
                # Expected score = P(win) + 0.5 * P(draw).
                expected = probs[:, 0] + probs[:, 1] * 0.5
                actual = target[:, 0] + target[:, 1] * 0.5
                score_mae += float((expected - actual).abs().sum().item())
            else:
                v_pred = out_v.reshape(-1)
                value_ce += float(torch.nn.functional.mse_loss(v_pred, v_batch, reduction="sum"))
                value_brier += float(((v_pred - v_batch) ** 2).sum())
                mean_p_true += float(v_pred.sum())
                score_mae += float(((v_pred * 0.5 + 0.5) - (v_batch * 0.5 + 0.5)).abs().sum())

    if was_training:
        model.train()
    n = max(total, 1)
    pn = max(policy_n, 1.0)
    return {
        "eval_n": float(total),
        "eval_policy_n": float(policy_n),
        "eval_policy_ce": policy_ce / pn,
        "eval_policy_top1": policy_top1 / pn,
        "eval_value_ce": value_ce / n,
        "eval_value_brier": value_brier / n,
        "eval_mean_p_true": mean_p_true / n,
        "eval_score_mae": score_mae / n,
    }


def build_from_run(
    run_root: pathlib.Path | str,
    count: int = 2048,
    seed: int = 0,
    out_path: pathlib.Path | str | None = None,
) -> pathlib.Path:
    """Build the eval set from a run's newest state file (its replay buffer)."""
    import torch

    root = pathlib.Path(run_root)
    states = sorted((root / "state").glob("state-*.pt"), reverse=True)
    if not states:
        raise FileNotFoundError(f"no state files under {root / 'state'}")
    from .resume import _examples_from_npz

    chosen_state: pathlib.Path | None = None
    examples: list[Any] | None = None
    for state_path in states:
        try:
            state = torch.load(state_path, map_location="cpu", weights_only=False)
        except Exception:  # noqa: BLE001, S112 - skip unreadable state candidates
            continue
        if not isinstance(state, dict):
            continue
        blob = state.get("buffer_npz")
        if blob:
            examples = _examples_from_npz(bytes(blob))
            chosen_state = state_path
            break
        legacy = state.get("buffer_examples")
        if legacy:
            examples = list(legacy)
            chosen_state = state_path
            break
    if chosen_state is None or examples is None:
        raise ValueError(
            f"no state file under {root / 'state'} carries a replay buffer "
            "(all buffer-less, saved under memory pressure); pass --from-spool instead"
        )
    return build_eval_set(
        examples,
        pathlib.Path(out_path) if out_path else root / EVAL_SET_FILENAME,
        count=count,
        seed=seed,
        metadata={
            "source": "run_state",
            "run_root": str(root),
            "state_file": chosen_state.name,
        },
    )


def build_from_spool(
    spool_dir: pathlib.Path | str,
    out_path: pathlib.Path | str | None = None,
    count: int = 2048,
    seed: int = 0,
    worker_prefix: str | None = None,
) -> pathlib.Path:
    """Build a NEUTRAL eval set from finished spool games.

    ``worker_prefix="sf"`` builds it from Stockfish-labelled games, which makes
    the metric comparable ACROSS lineages and champions - the self-play-built
    set is biased toward whatever model generated it.
    """
    from .rust_workers import INBOX_DIRNAME, PROCESSED_DIRNAME, RecordError, read_game_record

    inbox = pathlib.Path(spool_dir) / INBOX_DIRNAME
    candidates: list[tuple[float, pathlib.Path]] = []
    for directory in (inbox / PROCESSED_DIRNAME, inbox):
        if not directory.is_dir():
            continue
        for path in directory.glob("game-*.jsonl"):
            if worker_prefix and path.stem.split("-")[1:2] != [worker_prefix]:
                continue
            try:
                candidates.append((path.stat().st_mtime, path))
            except OSError:
                continue
    if not candidates:
        raise FileNotFoundError(
            f"no spool games under {inbox}"
            + (f" for worker {worker_prefix!r}" if worker_prefix else "")
        )

    examples: list[dict[str, Any]] = []
    # Newest first (mtime, not filename/UUID order) so a bounded read covers
    # recent play.
    candidates.sort(key=lambda item: item[0], reverse=True)
    for _mtime, path in candidates[:max(count * 4, 32)]:
        try:
            record = read_game_record(path)
        except RecordError:
            continue
        for ex in record["examples"]:
            raw_mask = ex.get("policy_mask")
            if raw_mask is None:
                raw_mask = 0.0 if ex.get("policy_masked") else 1.0
            examples.append(
                {
                    "board_tensor": ex["board_tensor"],
                    "policy": ex["policy"],
                    "value": ex["value"],
                    "policy_mask": float(raw_mask),
                }
            )
        if len(examples) >= count * 4:
            break
    out = pathlib.Path(out_path) if out_path else inbox.parent / EVAL_SET_FILENAME
    return build_eval_set(
        examples,
        out,
        count=count,
        seed=seed,
        metadata={
            "source": "spool",
            "spool_dir": str(spool_dir),
            "worker_prefix": worker_prefix,
        },
    )


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=["build", "build-sf", "score"])
    parser.add_argument("--run-root", default="runs/scratch/night-v2-2026-12-09d")
    parser.add_argument("--out", default=None)
    parser.add_argument("--count", type=int, default=2048)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--checkpoint", default=None)
    parser.add_argument(
        "--value-head",
        choices=["scalar", "wdl"],
        default=None,
        help="override the checkpoint's value-head layout (default: infer from model)",
    )
    args = parser.parse_args()

    root = pathlib.Path(args.run_root)
    out = pathlib.Path(args.out) if args.out else root / EVAL_SET_FILENAME
    if args.command == "build":
        path = build_from_run(
            root,
            count=args.count,
            seed=args.seed,
            out_path=out if args.out else None,
        )
        data = load_eval_set(path)
        print(f"[eval-set] wrote {path} with {data['planes'].shape[0]} positions")
        return 0
    if args.command == "build-sf":
        path = build_from_spool(
            root / "spool", out_path=out, count=args.count, seed=args.seed, worker_prefix="sf"
        )
        data = load_eval_set(path)
        print(f"[eval-set] wrote {path} from Stockfish rows: {data['planes'].shape[0]} positions")
        return 0

    import torch

    from .pipeline import _load_champion

    ckpt = (
        pathlib.Path(args.checkpoint)
        if args.checkpoint
        else max((root / "checkpoints").glob("ckpt-*.pt"))
    )
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    loaded = _load_champion(ckpt, device)
    if loaded is None:
        raise SystemExit(f"could not load {ckpt}")
    model, tag, _elo = loaded
    data = load_eval_set(out)
    value_head = args.value_head or getattr(model.config, "value_head", "wdl")
    scores = score(model, data, device, value_head=value_head)
    print(f"[eval-set] {tag}: " + " ".join(f"{k}={v:.4f}" for k, v in scores.items()))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
