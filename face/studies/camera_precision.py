"""Repeat the MUCT graph versus WCCN contrast on 10,000 paired owner draws."""

import argparse
from pathlib import Path

import numpy as np

from ..reviews.teacher_study.analysis.compact_head import CompactHead
from . import camera_scores, camera_study, image_train, metric_study


def run(work, out):
    runs = {"graph": [], "wccn": []}
    for seed in image_train.SEEDS:
        panel = np.load(work / "a0" / f"seed-{seed}.npy", allow_pickle=False)
        for method, results in runs.items():
            head = CompactHead.load(work / "score-a0" / f"{seed}-{method}.npz")
            val, test = camera_scores.split(head.encode(panel))
            _, scores = camera_scores.evaluate(val, test, reps=10000)
            results.append(scores)
        print(seed, flush=True)
    rows = []
    for reps in (2000, 10000):
        sample = {
            method: [
                {
                    key: {metric: v[: reps + 1] for metric, v in s.items()}
                    for key, s in result.items()
                }
                for result in values
            ]
            for method, values in runs.items()
        }
        rows.extend({"draws": reps, **row} for row in camera_study._summaries(sample))
    metric_study._save(out, rows)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--work", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    run(**vars(parser.parse_args()))
