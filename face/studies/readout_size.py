"""Development-only sensitivity to the number of owners used for adaptation.

Keep validation owners fixed. Prefixes are nested within a repeat and paired
across seeds and methods. All log-TARs and differences are fractions.
"""

import argparse
from pathlib import Path
from tempfile import TemporaryDirectory
from time import monotonic

import numpy as np
import torch

from . import channel_transfer as ct
from . import image_train, metric_study, readout, readout_budget
from .quality_alignment import _unit

SIZES = (8, 16, 32)
REPEATS = 8
METHODS = ("spatial", "output", "matched", "affine", "pool")
RIDGE = 4.0
STRENGTH = 30


def subsets(fit):
    """Reset the RNG for each panel and encoder. Draw only from fitting owners."""
    if len(fit) < max(SIZES) or len(np.unique(fit)) != len(fit):
        raise ValueError("Expected enough distinct fitting owners")
    rng = np.random.default_rng(9212)
    for repeat in range(REPEATS):
        order = rng.permutation(fit)
        for size in SIZES:
            yield repeat, size, order[:size]


def rates(block):
    for method in METHODS:
        model, residual, _ = block.adapt(method, ridge=RIDGE)
        z = _unit((residual @ model.axes) * model.scale(STRENGTH))
        area, _, _ = ct.calibrate(readout_budget.pairs(z))
        yield method, area


def scores(runs, panel, seed):
    data, (fit, val) = readout_budget.development(runs, panel, seed)
    inputs = readout.Inputs.build(*data)
    del data
    for repeat, size, subset in subsets(fit):
        block = inputs.block(subset, val)
        for method, area in rates(block):
            yield {
                "panel": panel,
                "seed": seed,
                "repeat": repeat,
                "size": size,
                "method": method,
                "ridge": RIDGE,
                "strength": STRENGTH,
                "log_tar": area,
            }


def summary(panel, rows):
    """First average the four seeds, then count wins across the eight draws."""
    cube = np.full((REPEATS, len(SIZES), len(METHODS), len(image_train.SEEDS)), np.nan)
    for r in rows:
        idx = (
            r["repeat"],
            SIZES.index(r["size"]),
            METHODS.index(r["method"]),
            image_train.SEEDS.index(r["seed"]),
        )
        if (
            r["panel"] != panel
            or not 0 <= r["repeat"] < REPEATS
            or not 0 <= r["log_tar"] <= 1
            or not np.isnan(cube[idx])
        ):
            raise ValueError("Invalid or repeated development result")
        cube[idx] = r["log_tar"]
    if np.isnan(cube).any():
        raise ValueError("Missing paired development result")
    for size, means in zip(SIZES, cube.mean(axis=3).transpose(1, 2, 0), strict=True):
        spatial = means[0]
        for method, other in zip(METHODS[1:], means[1:], strict=True):
            delta = spatial - other
            yield {
                "panel": panel,
                "size": size,
                "method": method,
                "repeats": REPEATS,
                "spatial_mean": spatial.mean(),
                "spatial_min": spatial.min(),
                "spatial_max": spatial.max(),
                "other_mean": other.mean(),
                "other_min": other.min(),
                "other_max": other.max(),
                "delta_mean": delta.mean(),
                "delta_min": delta.min(),
                "delta_max": delta.max(),
                "wins": int((delta > 0).sum()),
            }


def run(runs, out):
    if out.exists():
        raise FileExistsError(out)
    start = monotonic()
    points, results = [], []
    for panel in readout_budget.PANELS:
        rows = []
        for seed in image_train.SEEDS:
            rows.extend(scores(runs, panel, seed))
            print(panel, seed, round(monotonic() - start, 1), "seconds", flush=True)
        results.extend(summary(panel, rows))
        points.extend(rows)
    out.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=out.parent) as temp:
        stage = Path(temp)
        metric_study._save(stage / "points.csv", points)
        metric_study._save(stage / "summary.csv", results)
        stage.rename(out)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--runs", type=Path, default=Path("runs"))
    parser.add_argument("--out", type=Path, default=Path("runs/quality/readout-size"))
    torch.set_num_threads(1)
    run(**vars(parser.parse_args()))
