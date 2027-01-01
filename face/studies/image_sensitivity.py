"""Post-hoc precision and seed sensitivity of the late conditional KL contrast.

The first 1,000 paired draws repeat the locked analysis. No selection or
decision is made here. Resampling four seed pairs is descriptive only.
"""

import argparse
import csv
from pathlib import Path

import numpy as np

from . import image_report

REPS = 10_000
SEED_DRAW = 7813
METRICS = ("tar_1000", "roc_1000", "tar_10000", "roc_10000")


def _interval(metric, mode, point, draws):
    low, high = np.quantile(draws, [0.025, 0.975])
    return {
        "metric": metric,
        "mode": mode,
        "reps": len(draws),
        "bootstrap_seed": image_report.DRAW_SEED,
        "seed_resampling_rng": SEED_DRAW if mode == "resample_seeds" else "",
        "delta": point,
        "ci95_low": low,
        "ci95_high": high,
    }


def sensitivity(metric, rows):
    """Summarize paired differences with one row per seed, point in column 0."""
    n = len(image_report.SEEDS)
    if rows.shape != (n, REPS + 1) or not np.isfinite(rows).all():
        raise ValueError("Expected finite, paired point and bootstrap differences")
    mean = rows.mean(axis=0)
    yield _interval(metric, "locked", mean[0], mean[1 : image_report.DRAWS + 1])
    yield _interval(metric, "extended", mean[0], mean[1:])
    for index, seed in enumerate(image_report.SEEDS):
        reduced = np.delete(rows, index, axis=0).mean(axis=0)
        yield _interval(metric, f"omit_{seed}", reduced[0], reduced[1:])
    # Draw entire seed pairs, retaining the same owner draw for all sampled seeds.
    indices = np.random.default_rng(SEED_DRAW).integers(n, size=(n, REPS))
    sampled = rows[indices, np.arange(1, REPS + 1)].mean(axis=0)
    yield _interval(metric, "resample_seeds", mean[0], sampled)


def run(embeddings: Path, late: Path, out: Path, five=False):
    if out.exists():
        raise FileExistsError(out)
    if embeddings.resolve() == late.resolve():
        raise ValueError("Expected original and switched directories")
    differences = {k: [] for k in METRICS}
    for seed in image_report.SEEDS:
        directory = f"seed-{seed}"
        full = image_report._score(embeddings / directory / "A5v2.npz", REPS, five)
        switched = image_report._score(late / directory / "A3.npz", REPS, five)
        for key in METRICS:
            differences[key].append(full[key] - switched[key])
    rows = [
        row
        for key, data in differences.items()
        for row in sensitivity(key, np.stack(data))
    ]
    with out.open("x", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--embeddings", type=Path, required=True)
    parser.add_argument("--late", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--five", action="store_true")
    run(**vars(parser.parse_args()))
