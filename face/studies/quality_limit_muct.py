"""Follow-up on MUCT with a fixed correction floor from calibration images only."""

import argparse
from pathlib import Path

import numpy as np
import torch

from . import (
    camera_scores,
    metric_study,
    quality_mirror,
    quality_mirror_muct,
    quality_muct,
)


def assess(panels, axes, reps=2000):
    rows = []
    size = len(next(iter(panels.values()))[0]) // 2
    draws = camera_scores._draws(size, size, reps, 7843, 5)
    masks = camera_scores.split(np.arange(2 * size))
    samples = {k: [] for k in ("cosine", "angular", "quartile", "median")}
    for seed, (x, flip) in panels.items():
        d, r = quality_mirror.geometry(x, flip)
        cal_r, check_r = (r[i, :, 0] for i in masks)
        low = check_r < np.quantile(cal_r, 0.1)
        groups = (low[:, None, :5, None].astype(int) + low[None, :, None, 5:]).reshape(
            size, size, 25
        )
        same = np.eye(size, dtype=bool)[..., None]
        for name, q in (
            ("cosine", None),
            ("angular", 0),
            ("quartile", 0.25),
            ("median", 0.5),
        ):
            floor = np.quantile(cal_r, q) if q else 0
            z = (
                d
                if q is None
                else quality_mirror.lift(d, 0.5 * np.maximum(r, floor) ** 2, axes[seed])
            )
            z = z.reshape(2 * size, 2, 5, -1)
            samples[name].append(quality_muct._evaluate(z, draws)[2])
            cal, test = (camera_scores._scores(z[i]) for i in masks)
            cut = camera_scores._calibrate(cal, draws[0][:1])[0]
            for g in range(3):
                pos, neg = (groups == g) & same, (groups == g) & ~same
                rows.append(
                    {
                        "seed": seed,
                        "method": name,
                        "low_endpoints": g,
                        "floor": floor,
                        "threshold": cut,
                        "genuine": pos.sum(),
                        "impostors": neg.sum(),
                        "tp": (test[pos] > cut).sum(),
                        "fa": (test[neg] > cut).sum(),
                    }
                )
    out = []
    base = np.mean(samples["cosine"], 0)
    for name, values in samples.items():
        point = np.mean(values, 0)
        out.append(
            {
                "method": name,
                **quality_muct._summary(point),
                **{
                    "delta_" + k: v
                    for k, v in quality_muct._summary(point - base).items()
                },
            }
        )
    return rows, out


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for k in ("runs", "out"):
        parser.add_argument("--" + k, type=Path, required=True)
    parser.add_argument("--device", default="mps")
    args = parser.parse_args()
    torch.set_num_threads(2)
    panels, _ = quality_mirror_muct._extract(args.runs, args.device)
    axes = {k: quality_mirror.axis(args.runs, k) for k in panels}
    rows, out = assess(panels, axes)
    args.out.mkdir(parents=True)
    metric_study._save(args.out / "rates.csv", rows)
    metric_study._save(args.out / "scores.csv", out)
