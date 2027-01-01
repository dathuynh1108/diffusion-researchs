"""Validation-only pilot for shared condition shifts on the MUCT camera panel.

The first half of the frozen owner permutation is split again, in order.
The second half is never scored. Validation ROC uses each stratum's own tail.
"""

import argparse
from collections import defaultdict
from pathlib import Path

import numpy as np

from . import camera_scores, camera_study, image_train, metric_head, metric_study
from .quality_alignment import _unit

GRID = (0.01, 0.1, 1.0, 10.0)
PERMUTATION_SEED = 7844


def _development(panel):
    # Split indices first, so only development images are ever indexed.
    indices = camera_scores.split(np.arange(len(panel)))[0]
    if len(indices) != 138:
        raise ValueError("Expected the MUCT development panel")
    return panel[indices[:69]], panel[indices[69:]]


def _scatter(x):
    """x has shape [people, ten conditions, features] in fixed condition order."""
    residual = x - x.mean(axis=1, keepdims=True)
    yield "shared", metric_head._gram(residual.mean(axis=0))
    rng = np.random.default_rng(PERMUTATION_SEED)
    # Shuffle whole vectors independently per identity, once across the grid.
    order = rng.permuted(np.broadcast_to(np.arange(10), residual.shape[:2]), axis=1)
    shuffled = residual[np.arange(len(x))[:, None], order]
    yield "permuted", metric_head._gram(shuffled.mean(axis=0))
    yield "wccn", metric_head._gram(residual)


def _variants(fit, validation):
    """Every method except condition_center maps one image without metadata."""
    if (
        fit.ndim != 4
        or fit.shape[1:3] != (2, 5)
        or validation.shape[1:] != fit.shape[1:]
    ):
        raise ValueError("Expected matching [people,2,5,d] camera panels")
    x, y = _unit(fit), _unit(validation)
    d = x.shape[-1]
    center = x.mean(axis=(0, 1, 2))
    centered = y - center
    yield "raw", "", y
    yield "center", "", _unit(centered)
    yield "condition_center", "", _unit(y - x.mean(axis=0))

    for name, scatter in _scatter(x.reshape(len(x), 10, d)):
        values, axes = np.linalg.eigh(metric_head._unit_trace(scatter))
        rotated = centered @ axes
        for strength in GRID:
            scale = (1 + strength * d * values) ** -0.5
            yield name, strength, _unit((rotated * scale) @ axes.T)


def _screen(panel, encoder, seed):
    fit, validation = _development(panel)
    for method, strength, z in _variants(fit, validation):
        _, scores = camera_scores.evaluate(z, z, reps=0)
        yield {
            "encoder": encoder,
            "seed": seed,
            "method": method,
            "strength": strength,
            "condition_at_inference": int(method == "condition_center"),
            "fit_owners": len(fit),
            "validation_owners": len(validation),
            **{f"log_tar_{k}": scores[k]["log_tar"][0] for k in camera_scores.STRATA},
        }


def _means(rows):
    groups = defaultdict(list)
    for row in rows:
        groups[row["method"], row["strength"]].append(row)
    for group in groups.values():
        if [r["seed"] for r in group] != list(image_train.SEEDS):
            raise ValueError("Incomplete A0 seed grid")
        out = dict(group[0], seed="mean")
        for key in camera_scores.STRATA:
            col = f"log_tar_{key}"
            out[col] = np.mean([r[col] for r in group])
        yield out


def run(runs: Path, out: Path):
    if out.exists():
        raise FileExistsError(out)
    original, work = runs / "graph_full", runs / "multiview"
    rows = []
    for seed in image_train.SEEDS:
        panel = camera_study._panel("a0", seed, original, work)
        rows.extend(_screen(panel, "a0", seed))
    rows += list(_means(rows))
    mobile = camera_study._panel("mobile", "mobile", original, work)
    rows.extend(_screen(mobile, "mobile", "mobile"))
    out.mkdir(parents=True)
    metric_study._save(out / "validation.csv", rows)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--runs", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    run(**vars(parser.parse_args()))
