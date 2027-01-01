"""Compare regularized within-class scatter fits on the MUCT development split."""

import argparse
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import torch

from . import (
    camera_extract,
    camera_study,
    image_train,
    metric_head,
    metric_study,
    pose_augment,
    pose_shared,
    pose_transfer,
)
from .quality_alignment import _unit

EXTRA = ("flip", "zoom", "shift", "brightness")
GRID = (10, 30, 100, 300, 1000)


def _read(path):
    with np.load(path, allow_pickle=False) as data:
        if sorted(data.files) != sorted(EXTRA):
            raise ValueError("Expected exactly four transformations")
        result = {k: data[k] for k in EXTRA}
    for z in result.values():
        if (
            z.shape != (69, 2, 5, 512)
            or z.dtype != np.float32
            or not np.allclose(np.linalg.norm(z, axis=-1), 1, rtol=0, atol=1e-6)
        ):
            raise ValueError("Expected one unit training vector per transformed image")
    return result


def cache(runs: Path, out: Path):
    root = runs / "quality/views"
    if root.exists() or (out / "audit.csv").exists():
        raise FileExistsError("Training transforms already cached")
    fit, _ = pose_shared._development(np.arange(276))
    pixels = camera_extract.checked(runs / "multiview/muct", "crops")[fit].reshape(
        69, 10, 112, 112, 3
    )
    audit = []
    with TemporaryDirectory(dir=root.parent, prefix=".views-") as tmp:
        stage = Path(tmp)
        for seed in image_train.SEEDS:
            extra, details = pose_augment._extra(runs, seed, pixels, fit)
            path = stage / f"{seed}.npz"
            np.savez(path, **{k: extra[k] for k in EXTRA})
            restored = _read(path)
            for k in EXTRA:
                np.testing.assert_array_equal(restored[k], extra[k])
            audit.extend(details)
            print("Verified training transforms", seed, flush=True)
        stage.rename(root)
    out.mkdir(parents=True, exist_ok=True)
    metric_study._save(out / "audit.csv", audit)


def _balanced(flip, zoom):
    """One extra view per original. Each owner/camera receives both transforms."""
    if flip.shape != zoom.shape or flip.ndim != 4 or flip.shape[1:3] != (2, 5):
        raise ValueError("Expected corresponding [owner,2,5,d] arrays")
    parity = (np.arange(len(flip))[:, None] + np.arange(10)) % 2
    return np.where(parity.reshape(-1, 2, 5, 1) == 0, flip, zoom)


def _scatters(x, extra):
    """Use a common unaugmented center and a separately trace-normalized scatter."""
    z = _unit(x)
    if any(extra[k].shape != z.shape for k in EXTRA):
        raise ValueError("Unexpected fit shape")
    f, a, s, b = (_unit(extra[k]) for k in EXTRA)
    center = z.mean(axis=(0, 1, 2))
    for key, views in (
        ("wccn", ()),
        ("flip", (f,)),
        ("zoom", (a,)),
        ("balanced", (_balanced(f, a),)),
        ("flip_zoom", (f, a)),
        ("all", (f, a, s, b)),
    ):
        pooled = np.concatenate((z, *views), axis=1).reshape(len(z), -1, z.shape[-1])
        yield (
            key,
            pooled.shape[1],
            center,
            metric_head._unit_trace(metric_head._within(pooled)),
        )


def _screen(x, extra, val, seed):
    for key, views, center, scatter in _scatters(x, extra):
        heads = {
            strength: pose_transfer.head(scatter, center, strength) for strength in GRID
        }
        for strength, row in pose_augment._screen(heads, val).items():
            yield {
                "seed": seed,
                "method": key,
                "fit_views_per_owner": views,
                "strength": strength,
                "log_tar": row["log_tar"],
            }


def _select(rows):
    scores = {}
    for row in rows:
        key = (row["method"], row["strength"])
        scores.setdefault(key, []).append(row)
    values = {}
    choices = {}
    means = []
    for (key, strength), group in scores.items():
        if [r["seed"] for r in group] != list(image_train.SEEDS):
            raise ValueError("Expected all four training seeds in order")
        entries = np.array([r["log_tar"] for r in group])
        point = float(entries.mean())
        item = dict(group[0], seed="mean", log_tar=point)
        means.append(item)
        if key not in choices or point > choices[key]["log_tar"]:
            choices[key] = item
            values[key] = entries
    best = []
    for key, item in choices.items():
        result = {k: v for k, v in item.items() if k != "seed"}
        for other in ("wccn", "flip"):
            diff = values[key] - values[other]
            result["gain_vs_" + other] = float(diff.mean())
            result["positive_seeds_vs_" + other] = int((diff > 0).sum())
        best.append(result)
    return means, best


def run(runs: Path, out: Path):
    rows = []
    for seed in image_train.SEEDS:
        extras = _read(runs / "quality/views" / f"{seed}.npz")
        raw = camera_study._panel("a0", seed, runs / "graph_full", runs / "multiview")
        fit, val = pose_shared._development(raw)
        rows.extend(_screen(fit, extras, val, seed))
    means, best = _select(rows)
    out.mkdir(parents=True, exist_ok=True)
    metric_study._save(out / "validation.csv", rows + means)
    metric_study._save(out / "best.csv", best)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("runs", "out"):
        parser.add_argument("--" + key, type=Path, required=True)
    parser.add_argument(
        "--cache",
        action="store_true",
        help="Encode the four fit-only transformations before screening",
    )
    args = parser.parse_args()
    torch.set_num_threads(2)
    if args.cache:
        cache(args.runs, args.out)
    run(args.runs, args.out)
