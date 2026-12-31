"""Hold query images fixed and change the side represented in a known person's reference."""

import argparse
from pathlib import Path

import numpy as np

from .connectivity_eval import _write
from .motion_data import REPLICA
from .motion_order import correct
from .motion_templates import load, select, unit
from .score import require


def triples(g, minimum):
    """Pick similar absolute offsets within each half, independently of embeddings."""
    require(minimum > 0.075, "Overlapping roles")
    valid = g[..., 0] >= 0.5
    y = g[..., 1]
    outer = (valid & (y <= -minimum))[..., :, None] & (valid & (y >= minimum))[..., None, :]
    gap = np.where(outer, abs(y[..., :, None] + y[..., None, :]), np.inf)
    left, right = np.divmod(gap.reshape(*y.shape[:2], -1).argmin(-1), y.shape[-1])
    center = np.where(valid, abs(y), np.inf)
    keep = (outer.any(axis=(2, 3)) & (center.min(-1) <= 0.075)).all(1)
    return keep, np.stack((left, center.argmin(-1), right), axis=2)


def test_order(a, b):
    # Both contrasts use increasing signed offset. The product tests hidden order in B.
    scores = a @ b.T
    credit = correct(scores)
    n = len(a)
    return np.stack(
        (credit.diagonal(), (credit.sum(0) - credit.diagonal()) / (n - 1), scores.diagonal()),
        axis=1,
    )


def measures(z):
    left, front, right = (z[:, :, i] for i in range(3))
    lf, fr, lr = unit(front - left), unit(right - front), unit(right - left)
    same = (test_order(lf[:, 0], lf[:, 1]) + test_order(fr[:, 0], fr[:, 1])) / 2
    crossed = (test_order(fr[:, 0], lf[:, 1]) + test_order(lf[:, 0], fr[:, 1])) / 2
    bend = (lf - fr) / 2
    require(
        np.allclose(same[:, 2] - crossed[:, 2], 2 * (bend[:, 0] * bend[:, 1]).sum(1)),
        "Second contrast identity failed",
    )
    return {"same": same, "crossed": crossed, "symmetric": test_order(lr[:, 0], lr[:, 1])}


def report(name, panel, g, x, minimum):
    keep, idx = triples(g, minimum)
    n = int(keep.sum())
    require(n > 1, "Insufficient three-view support")
    pos = select(g[keep], idx[keep])[..., 1]
    z = unit(select(x[keep], idx[keep]).astype(float))
    out = measures(z)
    draws = np.random.default_rng(194).integers(n, size=(5000, n))
    for key, v in {**out, "same_minus_crossed": out["same"] - out["crossed"]}.items():
        mean, other, dot = v.mean(0)
        lo, hi = np.quantile(v[:, 0][draws].mean(1), [0.025, 0.975])
        yield {
            "panel": panel,
            "model": name,
            "min_outer": minimum,
            "labels": n,
            "median_abs_side_gap": np.median(abs(pos[:, :, 0] + pos[:, :, 2])),
            "median_abs_center": np.median(abs(pos[:, :, 1])),
            "reference": key,
            "own": mean,
            "low": lo,
            "high": hi,
            "other": other,
            "cosine": dot,
        }


def run(output):
    results = []
    for panel in ("first", "replica"):
        if panel == "first":
            _, g, x = load()
            g = g[1000:]
            x = {k: v[1000:] for k, v in x.items()}
        else:
            _, g, x = load(REPLICA, replica=True)
        for name, z in x.items():
            for minimum in (0.1, 0.15, 0.2):
                results.extend(report(name, panel, g, z, minimum))
    _write(output, results)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--output", type=Path, default=Path("runs/face-motion-v1/sides.csv"))
    run(**vars(p.parse_args()))
