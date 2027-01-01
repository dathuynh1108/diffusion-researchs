"""Leave a camera out before selecting the augmentation and shrinkage strength.

The 69 fit and 69 validation owners are disjoint. Use each seed's frozen
validation cutoff on 138 check owners. Average all seeds and held cameras
inside each paired check bootstrap, including the observed draw at index 0.
"""

import argparse
from pathlib import Path

import numpy as np
import torch

from . import (
    camera_extract,
    camera_scores,
    camera_study,
    image_train,
    metric_head,
    metric_study,
    pose_augment,
    pose_parity,
    pose_transfer,
    pose_unseen,
    quality_muct,
)
from .quality_alignment import _unit

GROUPS = {
    "wccn": ("wccn",),
    "flip": ("flip",),
    "alternative": ("shift", "brightness", "zoom"),
}


def _fit(x, extra, held):
    keep = np.arange(5) != held
    z = _unit(x[:, :, keep])
    n, _, _, d = z.shape
    center = z.mean((0, 1, 2))
    covariances = {}
    for name in ("wccn", "flip", *GROUPS["alternative"]):
        views = (
            z
            if name == "wccn"
            else np.concatenate([z, _unit(extra[name][:, :, keep])], axis=1)
        )
        covariances[name] = metric_head._unit_trace(
            metric_head._within(views.reshape(n, -1, d))
        )
    return center, covariances


def _pairs(model, x, held, *, validation):
    """Encode only relevant cameras, then take exactly the requested ordered pairs."""
    seen, unseen = pose_unseen.masks(held)
    keep = np.arange(5) != held if validation else np.ones(5, dtype=bool)
    mask = (seen if validation else unseen).reshape(5, 5)[np.ix_(keep, keep)]
    a, b = np.where(mask)
    z = _unit(model.encode(_unit(x[:, :, keep])))
    return (z[:, 0, a].transpose(1, 0, 2) @ z[:, 1, b].transpose(1, 2, 0)).transpose(
        1, 2, 0
    )


def _screen(fitted, val, held):
    weights = np.ones((1, len(val)), dtype=int)
    center, covariances = fitted
    results = {}
    for method, cov in covariances.items():
        for strength in pose_parity.GRID:
            head = pose_transfer.head(cov, center, strength)
            scores = _pairs(head, val, held, validation=True)
            cut = camera_scores._calibrate(scores, weights)
            rates = camera_scores._stratum(scores, weights, cut)
            results[method, strength] = rates["log_tar"][0], cut[0]
    return results


def _choose(screens):
    means = {
        key: np.mean([v[key][0] for v in screens.values()])
        for key in next(iter(screens.values()))
    }
    picks = {
        name: max((key for key in means if key[0] in methods), key=means.get)
        for name, methods in GROUPS.items()
    }
    return means, picks


def _check(fitted, check, held, weights, key, cut):
    center, covariances = fitted
    head = pose_transfer.head(covariances[key[0]], center, key[1])
    scores = _pairs(head, check, held, validation=False)
    rates = camera_scores._stratum(scores, weights, np.full(len(weights), cut))
    return np.stack([rates[k] for k in quality_muct.METRICS])


def _summaries(draws):
    scores, effects = [], []
    for cam in (*pose_unseen.CAMERAS, "mean"):
        summary = draws[cam] if cam != "mean" else np.mean(list(draws.values()), axis=0)
        by_method = dict(zip(GROUPS, summary, strict=True))
        for method, stats in by_method.items():
            scores.append(
                {"held": cam, "method": method, **quality_muct._summary(stats)}
            )
        for other in ("wccn", "alternative"):
            effects.append(
                {
                    "held": cam,
                    "lhs": "flip",
                    "rhs": other,
                    **quality_muct._summary(by_method["flip"] - by_method[other]),
                }
            )
    return scores, effects


def run(runs: Path, out: Path):
    if out.exists():
        raise FileExistsError(out)
    work = runs / "multiview"
    dev, check = camera_scores.split(np.arange(276))
    fit, val = dev[:69], dev[69:]
    pixels = camera_extract.checked(work / "muct", "crops")[fit].reshape(
        69, 10, 112, 112, 3
    )
    inputs = {}
    for seed in image_train.SEEDS:
        x = camera_study._panel("a0", seed, runs / "graph_full", work)
        extra, _ = pose_augment._extra(runs, seed, pixels, fit)
        inputs[seed] = x, extra
        print("Encoded fit views", seed, flush=True)
    weights = camera_scores._draws(69, 138, 2000, 7908, 5)[1]
    draws, selection, points = {}, [], []
    for held, cam in enumerate(pose_unseen.CAMERAS):
        fits = {s: _fit(x[fit], extra, held) for s, (x, extra) in inputs.items()}
        screens = {s: _screen(fits[s], x[val], held) for s, (x, _) in inputs.items()}
        means, picks = _choose(screens)
        for (method, strength), value in means.items():
            selection.append(
                {
                    "held": cam,
                    "method": method,
                    "strength": strength,
                    "validation_log_tar": value,
                    "selected": int((method, strength) in picks.values()),
                }
            )
        groups = []
        for name, key in picks.items():
            rates = []
            for seed, (x, _) in inputs.items():
                cut = screens[seed][key][1]
                sample = _check(fits[seed], x[check], held, weights, key, cut)
                rates.append(sample)
                points.append(
                    {
                        "held": cam,
                        "seed": seed,
                        "group": name,
                        "method": key[0],
                        "strength": key[1],
                        "cut": cut,
                        **dict(zip(quality_muct.METRICS, sample[:, 0], strict=True)),
                    }
                )
            groups.append(np.mean(rates, axis=0))
        draws[cam] = np.stack(groups)
        print(cam, picks, flush=True)
    scores, effects = _summaries(draws)
    out.mkdir(parents=True)
    for key, rows in (
        ("selection", selection),
        ("points", points),
        ("scores", scores),
        ("effects", effects),
    ):
        metric_study._save(out / (key + ".csv"), rows)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("runs", "out"):
        parser.add_argument("--" + key, type=Path, required=True)
    args = parser.parse_args()
    torch.set_num_threads(2)
    run(args.runs, args.out)
