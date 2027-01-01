"""MUCT sensitivity on the development half only, with one original image pass.

Each contrast averages the four paired seed differences within a split.
The ten overlapping splits describe sensitivity and do not provide independent
replicates. There is no calibration group and no transferred threshold.
"""

import argparse
from pathlib import Path

import numpy as np

from . import camera_scores, image_train, metric_study, pose_parity, pose_transfer
from .quality_alignment import _unit

CONTROLS = ("wccn", "permuted")
METRICS = ("log_tar", "roc_1000")
SPLIT_SEED = 7904


def splits():
    development = camera_scores.split(np.arange(276))[0]
    rng = np.random.default_rng(SPLIT_SEED)
    for _ in range(10):
        order = rng.permutation(development)
        yield order[:69], order[69:]


def rates(z):
    scores = camera_scores._scores(z)
    weights = np.ones((1, len(z)), dtype=np.int64)
    # Only ROC ranks are used. The unused cutoff cannot affect either rank metric.
    stats = camera_scores._stratum(scores, weights, np.ones(1))
    return np.array([stats["log_tar"][0], stats["roc"][0]])


def measure(raw, flip, fit, val):
    original = _unit(raw[val])
    return {
        name: rates(model.encode(original))
        for name, model in pose_transfer.heads(raw[fit], flip[fit], both=False)
        if name in ("augmented", *CONTROLS)
    }


def summarize(points):
    """points[split][seed][method] contains the two fractional validation rates."""
    for control in CONTROLS:
        for i, metric in enumerate(METRICS):
            values = np.array(
                [
                    [[seed["augmented"][i], seed[control][i]] for seed in split]
                    for split in points
                ]
            )
            delta = (values[:, :, 0] - values[:, :, 1]).mean(axis=1)
            # A tie in integer ROC hits can leave a roundoff-sized remainder.
            delta[np.abs(delta) < 1e-14] = 0
            yield {
                "metric": metric,
                "control": control,
                "strength": 100,
                "split_seed": SPLIT_SEED,
                "seeds": values.shape[1],
                "splits": len(delta),
                "wins": int((delta > 0).sum()),
                "ties": int((delta == 0).sum()),
                "augmented_mean": values[:, :, 0].mean(),
                "control_mean": values[:, :, 1].mean(),
                "delta_mean": delta.mean(),
                "delta_min": delta.min(),
                "delta_max": delta.max(),
                **{f"delta_{j:02d}": d for j, d in enumerate(delta, 1)},
            }


def run(runs, out):
    plan = tuple(splits())
    points = [[] for _ in plan]
    for seed in image_train.SEEDS:
        raw, flip = pose_parity.data(runs, seed)
        if raw.shape != (276, 2, 5, 512) or flip.shape != raw.shape:
            raise ValueError("Expected matching full-width MUCT A0 panels")
        for results, (fit, val) in zip(points, plan, strict=True):
            results.append(measure(raw, flip, fit, val))
        print(seed, len(plan), flush=True)
    out.mkdir(parents=True)
    metric_study._save(out / "validation.csv", list(summarize(points)))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("runs", "out"):
        parser.add_argument("--" + name, type=Path, required=True)
    run(**vars(parser.parse_args()))
