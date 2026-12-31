"""Audit the real-image transfer gap with a direct cosine distribution check."""

import argparse
from pathlib import Path

import numpy as np

from .connectivity_eval import _write
from .connectivity_rates import _calibrate, _tail
from .distance_real import data
from .distance_study import NEG, POS, SEED, read_data
from .score import require


def center(z, mean):
    shifted = z.astype(np.float64) - mean
    norm = np.linalg.norm(shifted, axis=-1, keepdims=True)
    require(np.all(norm > 0), "Cannot normalize a zero vector")
    return shifted / norm


def similarities(views):
    """Exactly the evaluation endpoints, with no graph or gallery."""
    panels = np.random.default_rng(SEED).permutation(1600).reshape(10, 160)
    for ids in panels:
        q = views[ids[:80], :12].reshape(-1, 512).astype(np.float64)
        yield q @ q.T


def threshold(views):
    n = 10 * int(NEG.sum())
    tails = [_tail(m[NEG], n // 1000) for m in similarities(views)]
    return _calibrate(tails, n)["threshold"]


def describe(dataset, views, cutoff):
    matrices = np.stack(list(similarities(views)))
    pos, neg = matrices[:, POS].ravel(), matrices[:, NEG].ravel()
    return {
        "dataset": dataset,
        "mean_vector_norm": float(np.linalg.norm(np.mean(views, axis=(0, 1), dtype=np.float64))),
        "genuine_median": float(np.median(pos)),
        "impostor_median": float(np.median(neg)),
        "impostor_p999": float(np.quantile(neg, 0.999)),
        "threshold": cutoff,
        "true_accepts": int((pos >= cutoff).sum()),
        "false_accepts": int((neg >= cutoff).sum()),
        "tar": float((pos >= cutoff).mean()),
        "far": float((neg >= cutoff).mean()),
    }


def run(synthetic, cutoffs, real, output):
    if output.exists():
        raise FileExistsError(output)
    views, rates = read_data(synthetic, cutoffs)
    cal, ev, _ = data(real)
    mu = cal.mean(axis=(0, 1), dtype=np.float64)
    rows = [
        describe("digiface", views, rates["cosine"]),
        describe("ms1mv2", ev, threshold(cal)),
        describe("ms1mv2_centered", center(ev, mu), threshold(center(cal, mu))),
    ]
    output.parent.mkdir(parents=True, exist_ok=True)
    _write(output, rows)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--synthetic", type=Path, default=Path("runs/face-review-v1/routing_data"))
    parser.add_argument(
        "--cutoffs", type=Path, default=Path("face/reviews/intervention/paths/rates.csv")
    )
    parser.add_argument("--real", type=Path, default=Path("runs/face-distance-v1/real_data"))
    parser.add_argument("--output", type=Path, default=Path("runs/face-distance-v1/shift.csv"))
    run(**vars(parser.parse_args()))
