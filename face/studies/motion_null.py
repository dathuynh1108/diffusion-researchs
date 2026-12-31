"""Post-hoc controls for identity carried by a subtracted direction predictor."""

import argparse
from collections import defaultdict
from dataclasses import replace
from pathlib import Path

import numpy as np

from .connectivity_eval import _write
from .motion_templates import cross, extremes, load, shared, templates, unit
from .score import require

SEED = 62731
DRAWS = 20


def assignments(n, rng):
    """Every row, two direction donors and one static donor are distinct."""
    require(n >= 4, "Need at least four identities")
    order = rng.permutation(n)
    result = np.empty((3, n), dtype=int)
    for k in range(3):
        result[k, order] = np.roll(order, k + 1)
    return result


def tangent_noise(center, rng):
    """Independent isotropic noise in each unit center's tangent plane."""
    noise = rng.standard_normal(center.shape)
    return unit(noise - (noise * center).sum(-1, keepdims=True) * center)


def rank(scores):
    """Bidirectional rank one with reciprocal tie credit."""

    def hits(s):
        top = s.max(1)
        return np.mean((s.diagonal() == top) / (s == top[:, None]).sum(1))

    return (hits(scores) + hits(scores.T)) / 2


def metrics(direction, predicted):
    """Evaluate unnormalized fitted outputs before normalizing for identification."""
    residual = direction - predicted
    aligned = (direction * predicted).sum(-1)
    score = cross(unit(residual))
    n = len(score)
    zero = not predicted.any()
    return {
        "prediction_mse": float((residual**2).sum(-1).mean()),
        "prediction_energy": float((predicted**2).sum(-1).mean()),
        "prediction_dot": float(aligned.mean()),
        "prediction_cosine": None if zero else float((direction * unit(predicted)).sum(-1).mean()),
        "prediction_rank": None if zero else rank(cross(unit(predicted))),
        "residual_rank": rank(score),
        "residual_same": float(score.diagonal().mean()),
        "residual_other": float((score.sum() - score.trace()) / (n * (n - 1))),
    }


def audit(fit, test, draws=DRAWS):
    d = test.direction
    zero = np.zeros_like(d)
    constant = np.broadcast_to(fit.direction.mean(axis=(0, 1)), d.shape)
    for method, pred in (
        ("zero", zero),
        ("constant", constant),
        ("ridge", shared(fit, test)),
    ):
        yield {"draw": 0, "test": "observed", "predictor": method, **metrics(d, pred)}
    for draw in range(1, draws + 1):
        rng = np.random.default_rng([SEED, draw])
        # Keep each donor's two training targets together, preserving their joint law.
        donor = assignments(len(fit.direction), rng)[0]
        shuffled = replace(fit, direction=fit.direction[donor])
        pred = shared(shuffled, test)
        left, right, other = assignments(len(d), rng)
        mismatched = np.stack((d[left, 0], d[right, 1]), axis=1)
        independent = tangent_noise(test.center, rng)
        # Change only B's static input, keeping all five original covariates.
        center = test.center.copy()
        center[:, 1] = test.center[other, 1]
        broken = shared(shuffled, replace(test, center=center))
        for name, target in (
            ("observed", d),
            ("unrelated", mismatched),
            ("tangent", independent),
        ):
            if name != "observed":
                yield {
                    "draw": draw,
                    "test": name,
                    "predictor": "zero",
                    **metrics(target, zero),
                }
            for method, y in (("shuffled", pred), ("shuffled_broken_center", broken)):
                yield {
                    "draw": draw,
                    "test": name,
                    "predictor": method,
                    **metrics(target, y),
                }


def summary(rows):
    groups = defaultdict(list)
    for row in rows:
        groups[row["model"], row["test"], row["predictor"]].append(row)
    for (model, test, method), group in groups.items():
        stats = {}
        for key in group[0]:
            if key.startswith(("prediction_", "residual_")):
                values = [r[key] for r in group]
                stats[key] = None if values[0] is None else float(np.mean(values))
        ranks = [r["residual_rank"] for r in group]
        yield {
            "model": model,
            "test": test,
            "predictor": method,
            "n_fit": group[0]["n_fit"],
            "n_test": group[0]["n_test"],
            "draws": len(group),
            **stats,
            "min_rank": min(ranks),
            "max_rank": max(ranks),
        }


def run(output):
    if any((output / file).exists() for file in ("summary.csv", "draws.csv")):
        raise FileExistsError(output)
    _, geometry, models = load()
    keep, idx = extremes(geometry)
    rows = []
    for name, features in models.items():
        fit, test = (
            templates(features[s], geometry[s], idx[s], keep[s])
            for s in (slice(500), slice(1000, None))
        )
        tags = {"model": name, "n_fit": len(fit.center), "n_test": len(test.center)}
        rows.extend({**tags, **r} for r in audit(fit, test))
        print("Completed", name, flush=True)
    output.mkdir(exist_ok=True, parents=True)
    _write(output / "draws.csv", rows)
    _write(output / "summary.csv", list(summary(rows)))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    run(**vars(parser.parse_args()))
