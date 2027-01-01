"""Post hoc matched decomposition of the successful single-view MUCT branch."""

import argparse
from collections import defaultdict
from pathlib import Path

import numpy as np

from . import (
    camera_scores,
    image_train,
    metric_head,
    metric_study,
    pose_parity,
    pose_transfer,
    quality_muct,
)
from .quality_alignment import _unit


def blocks(x, flip):
    a, b = (_unit(z).reshape(len(z), -1, z.shape[-1]) for z in (x, flip))
    mid = (a + b) / 2
    delta = (a - b) / 2
    within = metric_head._within(mid)
    odd = metric_head._gram(delta)
    independent = within + metric_head._within(delta)
    np.testing.assert_allclose(
        independent, (metric_head._within(a) + metric_head._within(b)) / 2, atol=1e-10
    )
    yield "mean", within
    yield "separate", independent
    yield "joint", within + odd
    yield "original", metric_head._within(a)
    yield "isotropic", within + np.eye(a.shape[-1]) * np.trace(odd) / a.shape[-1]


def fit_variants(x, flip, cal):
    center = _unit(x).mean(axis=(0, 1, 2))
    d = len(center)
    for method, scatter in blocks(x, flip):
        cov = metric_head._unit_trace(scatter)
        vals, axes = np.linalg.eigh(cov)
        projections = (_unit(cal) - center) @ axes
        for strength in pose_parity.GRID:
            z = _unit(projections / np.sqrt(1 + strength * d * vals.clip(min=0)))
            _, score = camera_scores.evaluate(z, z, reps=0)
            yield method, strength, score["all"]["log_tar"][0]


def geometry(scores):
    same = np.eye(len(scores), dtype=bool)
    true = scores[same].ravel()
    neg = scores[~same].ravel()
    m, k = len(true) // 5, len(neg) // 1000
    cut = np.partition(neg, -k - 1)[-k - 1]
    return {
        "positive_bottom20": np.partition(true, m)[:m].mean(),
        "negative_top001": np.partition(neg, -k)[-k:].mean(),
        "roc_cut": cut,
        "roc_tp": int((true > cut).sum()),
        "roc_fa": int((neg > cut).sum()),
    }


def run(runs, out):
    data = {s: pose_transfer.inputs(runs, s) for s in image_train.SEEDS}
    grid = defaultdict(list)
    for (x, flip), fit, cal, *_ in data.values():
        for key, strength, value in fit_variants(x[fit], flip[fit], x[cal]):
            grid[key, strength].append(value)
    selection = {
        name: max(pose_parity.GRID, key=lambda v: np.mean(grid[name, v]))
        for name, _ in grid
    }
    gridrows = [
        {
            "method": name,
            "strength": k,
            "validation": np.mean(values),
            "chosen": int(selection[name] == k),
        }
        for (name, k), values in grid.items()
    ]
    rows = []
    samples = defaultdict(list)
    draws = {
        name: camera_scores._draws(69, n, 2000, rng, 5)[1]
        for name, n, rng in (("ends", 138, 7902), ("middle", 100, 7903))
    }
    for seed, ((x, flip), fit, cal, check, subset, middle) in data.items():
        center = _unit(x[fit]).mean(axis=(0, 1, 2))
        for key, scatter in blocks(x[fit], flip[fit]):
            model = pose_transfer.head(
                metric_head._unit_trace(scatter), center, selection[key]
            )
            z = model.encode(_unit(x))
            cut = camera_scores._calibrate(
                camera_scores._scores(z[cal]), np.ones((1, len(cal)), int)
            )[0]
            for panel, ix, extra in (
                ("ends", check, None),
                ("middle", subset, model.encode(_unit(middle[0][:, 0]))),
            ):
                scores = pose_transfer.score_sets(z[ix], extra)
                arr = camera_scores._stratum(
                    scores, draws[panel], np.full(len(draws[panel]), cut)
                )
                stats = np.stack([arr[m] for m in quality_muct.METRICS])
                rows.append(
                    {
                        "panel": panel,
                        "seed": seed,
                        "method": key,
                        "strength": selection[key],
                        **geometry(scores),
                        **dict(zip(quality_muct.METRICS, stats[:, 0], strict=True)),
                    }
                )
                samples[panel, key].append(stats)
    means = {k: np.mean(a, axis=0) for k, a in samples.items()}
    effects = [
        {
            "panel": p,
            "lhs": "joint",
            "rhs": k,
            **quality_muct._summary(means[p, "joint"] - v),
        }
        for (p, k), v in means.items()
        if k != "joint"
    ]
    out.mkdir(parents=True)
    for name, records in (("grid", gridrows), ("points", rows), ("effects", effects)):
        metric_study._save(out / (name + ".csv"), records)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("runs", "out"):
        parser.add_argument("--" + name, type=Path, required=True)
    run(**vars(parser.parse_args()))
