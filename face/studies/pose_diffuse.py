"""Retune full-width nuisance metrics on MUCT development identities only.

Fit all scatters on the same 69 people. Evaluate ROC on the other 69 people
in the development half, averaging seeds at each fixed strength before tuning.
"""

import argparse
from pathlib import Path

import numpy as np

from ..reviews.teacher_study.analysis.compact_teacher import walk_blocks
from . import (
    camera_scores,
    camera_study,
    image_train,
    metric_head,
    metric_study,
    pose_shared,
)
from .quality_alignment import _unit

GRID = (0.1, 1, 10, 30, 100, 300, 1000)


def _scatters(x):
    """All terms have trace one before mixing. Only total ignores owner labels."""
    w = metric_head._unit_trace(metric_head._within(x))
    yield "wccn", w
    yield "total", metric_head._unit_trace(metric_head._gram(x - x.mean(axis=(0, 1))))
    p = next(v for key, v in walk_blocks(x) if key == "one")
    # A conjugate permutation assigns the same transition graph to shuffled
    # vectors within each person. Keep it fixed across seeds and strengths.
    shuffled = metric_head._shuffle(p, np.random.default_rng(881))
    for suffix, transition in (("", p), ("_shuffle", shuffled)):
        local = transition @ x
        g = metric_head._unit_trace(metric_head._within(local))
        # Directed transitions need not preserve the owner mean.
        r = metric_head._unit_trace(metric_head._gram(x - local))
        yield "graph" + suffix, (2 * w + g) / 3
        yield "residual" + suffix, (2 * w + r) / 3


def _variants(fit, validation, grid):
    if (
        fit.ndim != 4
        or fit.shape[1:3] != (2, 5)
        or validation.shape[1:] != fit.shape[1:]
    ):
        raise ValueError("Expected matching [people,2,5,d] panels")
    d = fit.shape[-1]
    x = _unit(fit).reshape(len(fit), 10, d)
    y = _unit(validation) - x.mean(axis=(0, 1))
    for name, scatter in _scatters(x):
        values, axes = np.linalg.eigh(scatter)
        projected = y @ axes
        for strength in grid:
            scale = (1 + strength * d * values) ** -0.5
            yield name, strength, _unit((projected * scale) @ axes.T)


def _screen(panel, seed, grid):
    fit, validation = pose_shared._development(panel)
    for method, strength, z in _variants(fit, validation, grid):
        _, scores = camera_scores.evaluate(z, z, reps=0)
        yield {
            "encoder": "a0",
            "seed": seed,
            "method": method,
            "strength": strength,
            "fit_owners": len(fit),
            "validation_owners": len(validation),
            **{f"log_tar_{k}": scores[k]["log_tar"][0] for k in camera_scores.STRATA},
        }


def _best(means):
    """Select one common strength per method, breaking ties toward less shrinkage."""
    result = {}
    for row in means:
        name = row["method"]
        result[name] = max(
            row, result.get(name, row), key=lambda r: (r["log_tar_all"], -r["strength"])
        )
    return list(result.values())


def screen(runs, grid):
    rows = []
    for seed in image_train.SEEDS:
        panel = camera_study._panel("a0", seed, runs / "graph_full", runs / "multiview")
        rows.extend(_screen(panel, seed, grid))
    means = list(pose_shared._means(rows))
    return rows + means, _best(means)


def run(runs: Path, out: Path):
    if out.exists():
        raise FileExistsError(out)
    rows, best = screen(runs, GRID)
    out.mkdir(parents=True)
    metric_study._save(out / "validation.csv", rows)
    metric_study._save(out / "best.csv", best)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--runs", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    run(**vars(parser.parse_args()))
