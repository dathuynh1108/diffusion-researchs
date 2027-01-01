"""Development-only MUCT camera transfer. No model or threshold is selected here.

69 fixed fit owners. Of the 69 validation owners, each group of 23 is scored
using only the other 46 for threshold estimation. The outer camera is removed
from both stages. Inner leave-one-camera-out thresholds use heads refit on three
retained cameras. Rates average the three equally sized held owner folds.
Rank diagnostics use all 69 validation owners and never define a cutoff for use.
After inspecting the absolute OOF cutoffs, the two shift variants separate a
change of score scale under a three-camera refit from a change of camera.
"""

import argparse
from pathlib import Path

import numpy as np

from . import (
    camera_scores,
    camera_study,
    image_train,
    metric_head,
    metric_study,
    pose_transfer,
    pose_unseen,
)
from .quality_alignment import _unit

STRENGTH = 100


def development(runs, seed):
    dev = camera_scores.split(np.arange(276))[0]
    raw = camera_study._panel("a0", seed, runs / "graph_full", runs / "multiview")[dev]
    path = runs / f"quality/muct-flip-{seed}.npy"
    flip = np.load(path, mmap_mode="r", allow_pickle=False)[dev[:69]]
    return raw[:69], flip.reshape(raw[:69].shape), raw[69:]


def folds(n):
    for group in np.split(np.arange(n), 3):
        yield np.delete(np.arange(n), group), group


def fit(x, mirror):
    """Reproduce the fixed-strength, one-pass WCCN controls in pose_nested."""
    x = _unit(x)
    center = x.mean((0, 1, 2))
    heads = {"raw": None}
    for name, views in (("wccn", x), ("flip", np.concatenate((x, _unit(mirror)), 1))):
        scatter = metric_head._within(views.reshape(len(x), -1, x.shape[-1]))
        heads[name] = pose_transfer.head(
            metric_head._unit_trace(scatter), center, STRENGTH
        )
    return heads


def pairs(head, x, camera=None):
    """Ordered, different-camera attempts. Optionally require a specific endpoint."""
    z = _unit(x)
    if head is not None:
        z = _unit(head.encode(z))
    a, b = np.where(~np.eye(z.shape[2], dtype=bool))
    if camera is not None:
        keep = (a == camera) | (b == camera)
        a, b = a[keep], b[keep]
    left, right = z[:, 0, a], z[:, 1, b]
    return (left.transpose(1, 0, 2) @ right.transpose(1, 2, 0)).transpose(1, 2, 0)


def negatives(scores):
    return scores[~np.eye(len(scores), dtype=bool)].ravel()


def cutoff(values):
    """First excluded score at a 0.1% empirical false-match budget. Accept strictly above."""
    k = values.size // 1000
    return -np.partition(-values, k)[k]


def thresholds(head, inner, observed):
    """Same 46 calibration identities for all policies, no outer camera input."""
    seen = negatives(pairs(head, observed))
    by_camera, unseen, retained = [], [], []
    for j, refit in enumerate(inner):
        by_camera.append(cutoff(negatives(pairs(head, observed, j))))
        unseen.append(negatives(pairs(refit, observed, j)))
        retained.append(negatives(pairs(refit, np.delete(observed, j, 2))))
    standard = cutoff(seen)
    pooled = cutoff(np.concatenate(unseen))
    shifts = [cutoff(a) - cutoff(b) for a, b in zip(unseen, retained, strict=True)]
    return {
        "standard": standard,
        "seen_max": max(by_camera),
        "oof_pool": pooled,
        "oof_max": max(map(cutoff, unseen)),
        "oof_shift": standard + pooled - cutoff(np.concatenate(retained)),
        "oof_shift_max": standard + max(0, *shifts),
    }


def rates(scores, threshold):
    positive = scores[np.arange(len(scores)), np.arange(len(scores))]
    return (positive > threshold).mean(), (negatives(scores) > threshold).mean()


def diagnostic(seen, held):
    """Describe the difference in high quantiles by location, scale and tail shape."""
    a, b = negatives(seen), negatives(held)
    qa, qb = cutoff(a), cutoff(b)
    za = (qa - a.mean()) / a.std()
    zb = (qb - b.mean()) / b.std()
    row = {
        "seen_q": qa,
        "held_q": qb,
        "delta_q": qb - qa,
        "location": b.mean() - a.mean(),
        "scale": za * (b.std() - a.std()),
        "shape": b.std() * (zb - za),
    }
    for key, scores in (("seen", seen), ("held", held)):
        weights = np.ones((1, len(scores)), dtype=np.int64)
        metrics = camera_scores._stratum(scores, weights, np.ones(1))
        row[f"{key}_roc_1000"] = metrics["roc"][0]
        row[f"{key}_log_tar"] = metrics["log_tar"][0]
    return row


def evaluate(train, mirror, validation, held):
    keep = np.arange(5) != held
    x, flip = train[:, :, keep], mirror[:, :, keep]
    observed = validation[:, :, keep]
    heads = fit(x, flip)
    inner = [fit(np.delete(x, j, 2), np.delete(flip, j, 2)) for j in range(4)]
    for name, model in heads.items():
        refits = [fold[name] for fold in inner]
        records = []
        for cal, evaluation in folds(len(validation)):
            cuts = thresholds(model, refits, observed[cal])
            seen = pairs(model, observed[evaluation])
            unseen = pairs(model, validation[evaluation], held)
            for policy, cut in cuts.items():
                tar0, fmr0 = rates(seen, cut)
                tar, fmr = rates(unseen, cut)
                records.append(
                    {
                        "policy": policy,
                        "cut": cut,
                        "seen_tar": tar0,
                        "seen_fmr": fmr0,
                        "held_tar": tar,
                        "held_fmr": fmr,
                    }
                )
        stats = diagnostic(pairs(model, observed), pairs(model, validation, held))
        yield name, records, stats


def means(records, keys):
    for key in dict.fromkeys(tuple(row[k] for k in keys) for row in records):
        group = [r for r in records if tuple(r[k] for k in keys) == key]
        scores = {
            k: np.mean([r[k] for r in group])
            for k in group[0]
            if k not in ("held", "seed", "method", "policy")
        }
        yield {**dict(zip(keys, key, strict=True)), **scores}


def run(runs, out):
    if out.exists():
        raise FileExistsError(out)
    points, drift = [], []
    for seed in image_train.SEEDS:
        data = development(runs, seed)
        for h, cam in enumerate(pose_unseen.CAMERAS):
            for method, folds_by_policy, stats in evaluate(*data, h):
                key = {"seed": seed, "held": cam, "method": method}
                drift.append({**key, **stats})
                points.extend(
                    {**key, **row} for row in means(folds_by_policy, ("policy",))
                )
        print(seed, flush=True)
    out.mkdir(parents=True)
    metric_study._save(out / "rates.csv", points)
    metric_study._save(out / "diagnostic.csv", drift)
    metric_study._save(
        out / "cameras.csv", list(means(points, ("held", "method", "policy")))
    )
    metric_study._save(out / "camera_drift.csv", list(means(drift, ("held", "method"))))
    metric_study._save(out / "summary.csv", list(means(points, ("method", "policy"))))
    metric_study._save(out / "drift.csv", list(means(drift, ("method",))))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("runs", "out"):
        parser.add_argument("--" + name, type=Path, required=True)
    run(**vars(parser.parse_args()))
