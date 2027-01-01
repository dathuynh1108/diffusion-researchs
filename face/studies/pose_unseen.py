"""Leave each camera out of both fitting and calibration in turn."""

import argparse
from collections import defaultdict
from pathlib import Path

import numpy as np

from . import (
    camera_scores,
    image_train,
    metric_study,
    pose_parity,
    pose_transfer,
    quality_muct,
)
from .quality_alignment import _unit

CAMERAS = "abcde"


def masks(held):
    if held not in range(5):
        raise ValueError("Unknown camera")
    a, b = np.indices((5, 5)).reshape(2, -1)
    unseen = (a == held) ^ (b == held)
    seen = (a != b) & ~unseen
    return seen, unseen


def compare(x, flip, fit, cal, check, held, w):
    keep = np.arange(5) != held
    seen, unseen = masks(held)
    all_heads = pose_transfer.heads(x[fit][:, :, keep], flip[fit][:, :, keep], False)
    for key, model in all_heads:
        if key not in ("augmented", "wccn"):
            continue
        z = model.encode(_unit(x))
        c = camera_scores._scores(z[cal])[:, :, seen]
        cut = camera_scores._calibrate(c, np.ones((1, len(cal)), int))[0]
        s = camera_scores._scores(z[check])[:, :, unseen]
        rates = camera_scores._stratum(s, w, np.full(len(w), cut))
        yield key, cut, np.stack([rates[m] for m in quality_muct.METRICS])


def run(runs, out):
    w = camera_scores._draws(69, 138, 2000, 7908, 5)[1]
    results = defaultdict(list)
    points = []
    dev, check = camera_scores.split(np.arange(276))
    for seed in image_train.SEEDS:
        x, flip = pose_parity.data(runs, seed)
        for held, cam in enumerate(CAMERAS):
            for name, cut, sample in compare(
                x, flip, dev[:69], dev[69:], check, held, w
            ):
                results[cam, name].append(sample)
                points.append(
                    {
                        "seed": seed,
                        "held": cam,
                        "method": name,
                        "cut": cut,
                        **dict(zip(quality_muct.METRICS, sample[:, 0], strict=True)),
                    }
                )
    means = {key: np.mean(rows, axis=0) for key, rows in results.items()}
    summary = []
    for cam in (*CAMERAS, "mean"):
        if cam == "mean":
            for method in ("wccn", "augmented"):
                means[cam, method] = np.mean(
                    [means[j, method] for j in CAMERAS], axis=0
                )
        a, b = means[cam, "augmented"], means[cam, "wccn"]
        summary.append(
            {
                "held": cam,
                "wccn": b[0, 0],
                "augmented": a[0, 0],
                "wccn_fmr": b[2, 0],
                "augmented_fmr": a[2, 0],
                **quality_muct._summary(a - b),
            }
        )
    out.mkdir(parents=True)
    metric_study._save(out / "effects.csv", summary)
    metric_study._save(out / "points.csv", points)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("runs", "out"):
        parser.add_argument("--" + name, type=Path, required=True)
    run(**vars(parser.parse_args()))
