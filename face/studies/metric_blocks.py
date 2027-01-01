"""Exploratory paired TAR changes within and across DigiFace filename blocks.

The two genuine strata share each model's threshold, calibrated on all
validation negatives at FMR 0.001. Block labels do not enter the scorer.
"""

import argparse
import csv
from pathlib import Path

import numpy as np

from ..reviews.teacher_study.analysis.compact_head import CompactHead
from . import image_report, image_verify, metric_study

METHODS = ("raw", "wccn", "graph")
PANELS = {"fresh": "face-metric", "main": "face-return-eval"}


def measure(val, test, same, reps=1000, seed=7811) -> np.ndarray:
    """Return [same, cross, overall] TARs with the observed sample in column 0.

    The boolean mask follows np.triu_indices(10, 1) for each test owner.
    Every draw resamples whole owners and recalibrates its own threshold.
    """
    val = image_verify._panel(val, 10)
    test = image_verify._panel(test, 10)
    if val.shape[2] != test.shape[2]:
        raise ValueError("Expected equal embedding dimensions")
    if not isinstance(reps, (int, np.integer)) or reps < 0:
        raise ValueError("Expected a nonnegative number of bootstrap draws")
    same = np.asarray(same)
    if same.dtype != np.bool_ or same.shape != (len(test), 45):
        raise ValueError("Expected a boolean [test owner, 45] mask")

    v, t = image_verify._draws(len(val), len(test), reps, seed, 10)
    total = same.size
    within = t @ same.sum(axis=1)
    if np.any((within == 0) | (within == total)):
        raise ValueError("Both genuine strata must be represented in every draw")
    cuts = image_verify._measure(val, v)[:, 0]
    # Reuse the exact dot products and clipping in the original verification run.
    positives = np.vstack([pos for _, _, pos in image_verify._blocks(test)])
    rates = np.empty((3, reps + 1))
    for r, (weights, cut) in enumerate(zip(t, cuts, strict=True)):
        accepted = positives > cut
        hits = weights @ accepted.sum(axis=1)
        inside = weights @ (accepted & same).sum(axis=1)
        rates[:, r] = (
            inside / within[r],
            (hits - inside) / (total - within[r]),
            hits / total,
        )
    return rates


def _reference(path, same):
    """Load observed TARs from the original counts, checking both denominators."""
    expected = {}
    n = int(same.sum())
    m = same.size - n
    with path.open(encoding="utf-8", newline="") as stream:
        for row in csv.DictReader(stream):
            if row["method"] not in METHODS:
                continue
            key = (row["method"], int(row["seed"]))
            if key in expected or (int(row["same"]), int(row["cross"])) != (n, m):
                raise ValueError(f"Duplicate or inconsistent block counts for {key}")
            a, b = int(row["same_hits"]), int(row["cross_hits"])
            expected[key] = [a / n, b / m, (a + b) / (n + m)]
    if set(expected) != {(k, s) for k in METHODS for s in image_report.SEEDS}:
        raise ValueError("Expected saved block counts for all methods and seeds")
    return expected


def _contrasts(panel, scores):
    """Subtract within the paired draw, including for the interaction."""
    for right in ("raw", "wccn"):
        delta = np.stack(
            [scores["graph", s] - scores[right, s] for s in image_report.SEEDS]
        )
        outcomes = {
            "same": delta[:, 0],
            "cross": delta[:, 1],
            "overall": delta[:, 2],
            "cross_minus_same": delta[:, 1] - delta[:, 0],
        }
        for metric, values in outcomes.items():
            points = values[:, 0]
            draws = values.mean(axis=0)
            lo, hi = np.quantile(draws[1:], (0.025, 0.975))
            yield {
                "panel": panel,
                "left": "graph",
                "right": right,
                "metric": metric,
                "mean": draws[0],
                "lo": lo,
                "hi": hi,
                "positive_seeds": int((points > 0).sum()),
                "min_seed": points.min(),
                "max_seed": points.max(),
            }


def run(original, frozen, work, data, results, out):
    if out.exists():
        raise FileExistsError(out)
    rows = []
    for panel, folder in PANELS.items():
        same = metric_study._same(data / folder)
        expected = _reference(results / panel / "blocks.csv", same)
        scores = {}
        for seed in image_report.SEEDS:
            src, _ = metric_study._source(panel, seed, frozen, original, work)
            raw = metric_study._load(src, metric_study.LAYOUT[panel])
            heads = results / panel / "heads" / f"seed-{seed}"
            for method in METHODS:
                if method == "raw":
                    val, test = raw
                else:
                    head = CompactHead.load(heads / f"{method}.npz")
                    val, test = (head.encode(x) for x in raw)
                rates = measure(val, test, same)
                if not np.array_equal(rates[:, 0], expected[method, seed]):
                    raise ArithmeticError(
                        f"Block counts disagree for {panel} {method} {seed}"
                    )
                scores[method, seed] = rates
            print(f"Verified {panel} seed {seed}", flush=True)
        rows.extend(_contrasts(panel, scores))
    metric_study._save(out, rows)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("original", "frozen", "work", "data", "results", "out"):
        parser.add_argument("--" + key, type=Path, required=True)
    run(**vars(parser.parse_args()))
