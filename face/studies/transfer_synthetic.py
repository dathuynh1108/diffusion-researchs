"""DigiFace Part 5 calibration sweep for weak full-width whitening.

Read only validation arrays. The first 69 identities fit all operators.
The remaining 931 provide ROC ranks for every candidate. The raw descriptor
is available as a fallback when no method improves mean log-TAR by >0.001.
"""

import argparse
import csv
from collections import defaultdict
from pathlib import Path

import numpy as np

from ..reviews.teacher_study.analysis.compact_head import CompactHead
from . import (
    image_train,
    image_verify,
    metric_study,
    pose_digiface,
    pose_parity,
    pose_transfer,
)
from .quality_alignment import _unit

GRID = (0.0001, 0.001, 0.003, 0.01, 0.03, 0.1)
METRICS = ("log_tar", "roc_1000", "roc_10000")
MARGIN = 0.001


def _validation(runs, seed):
    original = runs / "multiview/part5"
    flip = runs / "quality/part5-flip"
    checkpoint = runs / "graph_full/results" / f"seed-{seed}" / "A0/final.pt"
    paths = (original / f"seed-{seed}.npz", flip / f"seed-{seed}-flip.npz")
    expected = {
        "checkpoint": image_train.sha(checkpoint),
        "vectors": image_train.sha(paths[0]),
    }
    for folder in (original, flip):
        with (folder / "audit.csv").open() as f:
            (record,) = (r for r in csv.DictReader(f) if int(r["seed"]) == seed)
        if folder == flip:
            expected["flipped"] = image_train.sha(paths[1])
        if any(record[k] != sha for k, sha in expected.items()):
            raise ValueError("Unexpected Part 5 validation source")
    panels = []
    for path in paths:
        with np.load(path, allow_pickle=False) as archive:
            z = archive["val"]
        if (
            z.shape != (1000, 8, 512)
            or z.dtype != np.float32
            or not np.allclose(np.linalg.norm(z, axis=-1), 1, atol=1e-6, rtol=0)
        ):
            raise ValueError("Invalid Part 5 validation embeddings")
        panels.append(z)
    return tuple(panels)


def _heads(fit, grid):
    """Use the original-only fit mean as the optional offset for every method."""
    center = _unit(fit[0]).mean(axis=(0, 1, 2))
    zero = np.zeros_like(center)
    yield "raw", 0, False, CompactHead(np.eye(len(center)), zero)
    yield "center", 0, True, CompactHead(np.eye(len(center)), center)
    scatters = {
        key: cov
        for key, _, cov in pose_parity.scatters(*fit, False)
        if key in ("wccn", "augmented", "total_aug")
    }
    scatters["permuted"] = pose_transfer.flipped_scatter(*fit, permute=True)
    for key, cov in scatters.items():
        for a in grid:
            model = pose_transfer.head(cov, center, a)
            yield key, a, False, CompactHead(model.matrix, zero)
            yield key, a, True, model


def _screen(val, seed, grid=GRID):
    fit, cal = pose_digiface._development(val)
    weights = np.ones((1, len(cal)), dtype=np.int64)
    for method, a, centered, head in _heads(fit, grid):
        z = image_verify._panel(head.encode(cal), 8)
        # Keep the blockwise ROC ranks only, without transferring any cutoff.
        scores = image_verify._measure(z, weights, np.full((1, 2), np.inf))
        yield {
            "seed": seed,
            "method": method,
            "strength": a,
            "centered": int(centered),
            **{key: scores[key][0] for key in METRICS},
        }


def _summary(rows):
    by_seed = {r["seed"]: r["log_tar"] for r in rows if r["method"] == "raw"}
    grouped = defaultdict(list)
    for row in rows:
        row["delta_raw"] = row["log_tar"] - by_seed[row["seed"]]
        grouped[row["method"], row["strength"], row["centered"]].append(row)
    for values in grouped.values():
        if sorted(r["seed"] for r in values) != list(image_train.SEEDS):
            raise ValueError("Incomplete seed coverage")
        result = dict(values[0], seed="mean")
        for key in (*METRICS, "delta_raw"):
            result[key] = np.mean([r[key] for r in values])
        yield result


def _best(means):
    grouped = defaultdict(list)
    for row in means:
        grouped[row["method"], row["centered"]].append(row)
    for values in grouped.values():
        best = max(values, key=lambda r: (r["log_tar"], -r["strength"]))
        yield {**best, "above_margin": int(best["delta_raw"] > MARGIN)}


def run(runs: Path, out: Path):
    if out.exists():
        raise FileExistsError(out)
    rows = []
    for seed in image_train.SEEDS:
        rows.extend(_screen(_validation(runs, seed), seed))
        print(f"Validation seed {seed}", flush=True)
    means = list(_summary(rows))
    best = list(_best(means))
    out.mkdir(parents=True)
    metric_study._save(out / "validation.csv", rows + means)
    metric_study._save(out / "best.csv", best)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--runs", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    run(**vars(parser.parse_args()))
