"""Exploratory bridge between the original ArcFace and the late switch arms.

The prefix differs, while the optimizer, sampler and schedule are matched.
These contrasts compare complete policies and cannot identify an interaction
with a late-only intervention, which was never trained.
"""

import argparse
import csv
from pathlib import Path

import numpy as np

from . import image_report as report


def comparisons(embeddings: Path, late: Path, five=False):
    if embeddings.resolve() == late.resolve():
        raise ValueError("Expected separate original and switched directories")
    deltas = {"A5v2_then_A0": [], "A5v2_then_A3": []}

    def score(directory, arm):
        values = report._score(directory / f"{arm}.npz", report.DRAWS, five)
        return np.stack([values[k] for k in report.METRICS])

    for seed in report.SEEDS:
        folder = f"seed-{seed}"
        baseline = score(embeddings / folder, "A0")
        for arm in ("A0", "A3"):
            deltas[f"A5v2_then_{arm}"].append(score(late / folder, arm) - baseline)
    for method, paired in deltas.items():
        for seed, metrics in report._estimates(np.stack(paired)):
            for key, (point, low, high) in metrics.items():
                yield {
                    "method": method,
                    "control": "A0_full",
                    "seed": seed,
                    "metric": key,
                    "reps": report.DRAWS,
                    "bootstrap_seed": report.DRAW_SEED,
                    "delta": point,
                    "ci95_low": low,
                    "ci95_high": high,
                }


def run(embeddings: Path, late: Path, out: Path, five=False):
    if out.exists():
        raise FileExistsError(out)
    rows = list(comparisons(embeddings, late, five))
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
