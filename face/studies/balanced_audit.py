"""Independent point estimates for the eight-image filename-block panel.

Enumerate every unordered impostor pair. Integrate each genuine stratum's ROC
over exact log-FMR budget intervals against the same pooled negatives.
"""

import argparse
import csv
from itertools import product
from math import comb
from pathlib import Path

import numpy as np

from ..reviews.teacher_study.analysis.compact_head import CompactHead

SHAPE = (1000, 8, 512)
SEEDS = (42, 43, 44, 45)
METHODS = ("graph", "wccn")


def _pairs(x):
    z = np.asarray(x, dtype=np.float64)
    if z.ndim != 3 or len(z) < 2 or z.shape[1] != 8 or not z.shape[2]:
        raise ValueError("Expected [people, 8, dimension]")
    norms = np.linalg.norm(z, axis=2, keepdims=True)
    if not np.allclose(norms, 1, atol=1e-6, rtol=0):
        raise ValueError("Expected unit embeddings")
    z = z / norms

    a, b = np.triu_indices(8, 1)
    same = a // 2 == b // 2
    genuine = np.clip((z @ z.swapaxes(1, 2))[:, a, b], -1, 1)
    # Retain i < j only. Every ordered slot pair occurs once for these owners.
    i, j = np.triu_indices(len(z), 1)
    negatives = np.empty((64, comb(len(z), 2)))
    for row, (u, v) in zip(negatives, product(range(8), repeat=2), strict=True):
        row[:] = (z[:, u] @ z[:, v].T)[i, j]
    np.clip(negatives, -1, 1, out=negatives)
    return genuine[:, same].ravel(), genuine[:, ~same].ravel(), negatives.ravel()


def measure(x, threshold=None):
    """Choose a cut only if absent. Both log-TARs always use this split's ROC."""
    same, cross, impostors = _pairs(x)
    n = len(impostors)
    low, high = n // 10000, n // 1000
    boundary = n - 1 - high
    impostors.partition(boundary)
    tail = np.sort(impostors[boundary:])[::-1]
    if threshold is None:
        threshold = tail[high]

    # From k/n through (k+1)/n the first excluded impostor is tail[k].
    # Clipping the endpoints also handles a zero-width final interval.
    edges = np.r_[1e-4, np.arange(low + 1, high + 1) / n, 1e-3]
    widths = np.diff(np.log10(edges))

    def area(positive):
        rejected = np.searchsorted(np.sort(positive), tail[low:], side="right")
        return widths @ (len(positive) - rejected) / len(positive)

    return {
        "threshold": threshold,
        "fmr": np.mean(impostors > threshold),
        "tar_same": np.mean(same > threshold),
        "tar_cross": np.mean(cross > threshold),
        "log_same": area(same),
        "log_cross": area(cross),
    }


def run(work: Path, out: Path, neighbors=False):
    if out.exists():
        raise FileExistsError(out)
    directory = "part5" if neighbors else "balanced"
    rows = []
    if neighbors:
        with (work / "neighbors" / "validation.csv").open(encoding="utf-8") as f:
            (choice,) = {r["k"] for r in csv.DictReader(f) if int(r["selected"])}
    for seed in SEEDS:
        with np.load(work / directory / f"seed-{seed}.npz", allow_pickle=False) as f:
            if sorted(f.files) != ["test", "val"]:
                raise ValueError("Expected val and test only")
            arrays = {split: f[split] for split in ("val", "test")}
        for x in arrays.values():
            if (
                x.shape != SHAPE
                or x.dtype != np.float32
                or not np.allclose(np.linalg.norm(x, axis=2), 1, rtol=0, atol=1e-6)
            ):
                raise ValueError(f"Invalid input embeddings for seed {seed}")
        paths = {
            method: work / "score-a0" / f"{seed}-{method}.npz" for method in METHODS
        }
        if neighbors:
            paths["knn" + choice] = work / "neighbors" / f"{seed}-{choice}.npz"
        for method, path in paths.items():
            head = CompactHead.load(path)
            cut = None
            for split, x in arrays.items():
                estimates = measure(head.encode(x), cut)
                cut = estimates["threshold"]
                rows.append(
                    {"seed": seed, "method": method, "split": split, **estimates}
                )
        print(f"Audited seed {seed}", flush=True)

    with out.open("x", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--neighbors", action="store_true")
    parser.add_argument("--work", required=True, type=Path)
    parser.add_argument("--out", required=True, type=Path)
    run(**vars(parser.parse_args()))
