"""Test the mirror descriptor with the same four seeds and identical image pairs."""

import argparse
import csv
from pathlib import Path

import numpy as np

from . import (
    image_train,
    image_verify,
    metric_study,
    quality_ablation,
    quality_mirror,
    quality_study,
)


def _data(runs, seed):
    src = runs / "quality" / "mirror"
    with (src / "audit.csv").open() as f:
        (row,) = (r for r in csv.DictReader(f) if int(r["seed"]) == seed)
    if row["checkpoint"] != image_train.sha(
        runs / "graph_full/results" / f"seed-{seed}" / "A0/final.pt"
    ):
        raise ValueError("Mismatched mirror encoder")
    panels = []
    for label, suffix in (("vectors", ""), ("flipped", "-flip")):
        path = src / f"seed-{seed}{suffix}.npz"
        if row[label] != image_train.sha(path):
            raise ValueError("Unexpected mirror panel")
        panels.append(metric_study._load(path, (2000, 2000, 5)))
    return tuple(zip(*panels, strict=True))


def spectrum(z, u):
    """Entropy effective rank on eigenvalues of the centered covariance."""
    x = z.reshape(-1, z.shape[-1])
    mean = x.mean(0)
    centered = x - mean
    cov = centered.T @ centered / len(x)
    values = np.linalg.eigvalsh(cov)
    if values[-1] <= 0:
        raise ValueError("No remaining variation")
    positive = values[values > 0]
    probs = positive / positive.sum()
    projection = x @ u
    return {
        "mean_norm": np.linalg.norm(mean),
        "axis_mean": projection.mean(),
        "axis_sd": projection.std(),
        "trace": values.sum(),
        "min_variance": values[0],
        "max_variance": values[-1],
        "effective_rank": np.exp(-np.sum(probs * np.log(probs))),
    }


def _methods(x, flip, u):
    yield from quality_mirror.variants(x, flip, u)
    # Additional geometry controls, outside the primary contrast.
    d, r = quality_mirror.geometry(x, flip)
    b = 0.5 * r**2
    yield "orthogonal_513", np.concatenate((b * d, np.sqrt(1 - b * b)), axis=-1), 1
    residual = d - (d @ u)[..., None] * u
    residual /= np.linalg.norm(residual, axis=-1, keepdims=True)
    yield "remove_axis", quality_mirror.lift(residual, b, u), 1


def evaluate(seed, runs, draws):
    val, test = _data(runs, seed)
    u = quality_mirror.axis(runs, seed)
    scores, areas, geometry = [], {}, []
    for (name, x, scale), (key, y, t) in zip(
        _methods(*val, u), _methods(*test, u), strict=True
    ):
        if name != key or scale != t:
            raise ValueError("Different scoring variants")
        point, areas[name] = quality_study.measure(x, y, draws, scale=scale)
        if scale == 1 and y.shape[-1] == len(u):
            geometry.append({"seed": seed, "method": name, **spectrum(y, u)})
        scores.append({"seed": seed, "method": name, **point})
        print(seed, name, point["log_tar"], flush=True)

    def inputs(data):
        direction, r = quality_mirror.geometry(*data)
        return direction * r, r

    tau = next(r["threshold_1000"] for r in scores if r["method"] == "cosine")
    grid, params = quality_ablation.choose(inputs(val), draws[0], tau)
    test_inputs = inputs(test)
    for name, (_, combine, a, cuts) in params.items():
        point, areas[name] = quality_ablation.additive(
            *test_inputs, combine, a, draws[1], cuts
        )
        scores.append({"seed": seed, "method": name, **point})
    return scores, areas, geometry, [{"seed": seed, **r} for r in grid]


def run(runs, out):
    scores, geometry, grid, areas = [], [], [], []
    draws = image_verify._draws(2000, 2000, 1000, 7863, 5)
    for seed in image_train.SEEDS:
        rows, samples, moments, choices = evaluate(seed, runs, draws)
        scores.extend(rows)
        geometry.extend(moments)
        grid.extend(choices)
        areas.append(samples)
    effects = []
    for key in areas[0]:
        if key == "angular":
            continue
        diff = np.stack([a["angular"] - a[key] for a in areas])
        effects.append(
            {
                **quality_study.contrast("angular-" + key, diff.mean(0)),
                "positive": int((diff[:, 0] > 0).sum()),
            }
        )
    out.mkdir(parents=True, exist_ok=False)
    for name, table in (
        ("scores", scores),
        ("geometry", geometry),
        ("screen", grid),
        ("effects", effects),
    ):
        metric_study._save(out / f"{name}.csv", table)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for k in ("runs", "out"):
        parser.add_argument("--" + k, type=Path, required=True)
    run(**vars(parser.parse_args()))
