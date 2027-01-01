"""Check the stability of the four simultaneous bands using 10,000 owner draws."""

import argparse
from pathlib import Path

import numpy as np

from ..reviews.teacher_study.analysis.compact_head import CompactHead
from . import image_report, image_verify, metric_report, metric_study


def run(work, results, out):
    # Consume validation draws in the original order to preserve paired prefixes.
    # Only test ranks enter log-TAR. The dummy thresholds are never reported.
    _, weights = image_verify._draws(1000, 400, 10000, 7811, 10)
    scores = {}
    for seed in image_report.SEEDS:
        folder = f"seed-{seed}"
        with np.load(work / "fresh" / (folder + ".npz"), allow_pickle=False) as f:
            raw = f["test"]
        for key in ("graph", *(k for _, k in metric_study.PRIMARY)):
            path = results / "heads" / folder / (key + ".npz")
            x = raw if key == "raw" else CompactHead.load(path).encode(raw)
            draws = image_verify._measure(
                image_verify._panel(x, 10), weights, np.ones((len(weights), 2))
            )
            scores.setdefault(key, {})[seed] = draws
        print(seed, flush=True)
    rows = []
    for reps in (1000, 10000):
        samples = {
            key: {
                seed: {k: v[: reps + 1] for k, v in item.items()}
                for seed, item in runs.items()
            }
            for key, runs in scores.items()
        }
        _, contrasts = metric_report.summarize(
            samples, metric_study.PRIMARY, metric_study.PRIMARY
        )
        rows.extend(
            {"draws": reps, **row} for row in contrasts if row["metric"] == "log_tar"
        )
    metric_study._save(out, rows)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("work", "results", "out"):
        parser.add_argument("--" + key, type=Path, required=True)
    run(**vars(parser.parse_args()))
