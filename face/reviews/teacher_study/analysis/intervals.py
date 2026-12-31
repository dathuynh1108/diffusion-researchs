"""Pointwise paired, owner-level uncertainty for the frozen pilot."""

import argparse
from pathlib import Path

import numpy as np

from .benchmark import write
from .cfp import load, scores


def weights(n, repeats, rng):
    w = rng.multinomial(n, np.ones(n) / n, size=repeats)
    return np.vstack([np.ones(n, dtype=int), w])


def neg_tail(z):
    n = z.shape[-1]
    flat = z.ravel()
    top = min(flat.size, 4096 + z.size // n)
    idx = np.argpartition(flat, -top)[-top:]
    idx = idx[np.argsort(flat[idx])[::-1]]
    i, j = (idx // n) % n, idx % n
    diff = i != j
    return flat[idx[diff]], i[diff], j[diff], flat[idx[-1]]


def thresholds(z, w, denom):
    n = z.shape[-1]
    slots = z.size // (n * n)
    budget = slots * (n * n - (w * w).sum(1)) // denom
    tail, i, j, _ = neg_tail(z)
    mass = (w[:, i] * w[:, j]).cumsum(1)
    if np.any(mass[:, -1] <= budget):
        raise ArithmeticError("Tail cannot support recalibration")
    return tail[(mass <= budget[:, None]).sum(1)]


def estimate(z, w, limits):
    n = z.shape[-1]
    pos = np.diagonal(z, axis1=-2, axis2=-1).reshape(-1, n)
    slots = len(pos)
    marginal = np.flatnonzero((pos <= (limits.max())).any(0))
    a = pos[:, marginal][None, :, :] <= limits[:, None, None]
    tar = 1 - ((a.sum(1) * w[:, marginal]).sum(1) / (slots * n))
    neg, i, j, min_examined = neg_tail(z)
    if limits.min() < min_examined:
        raise ArithmeticError("Need a larger negative tail")
    keep = neg > limits.min()
    numerator = ((w[:, i[keep]] * w[:, j[keep]]) * (neg[keep] > limits[:, None])).sum(1)
    return np.column_stack((tar, numerator / (slots * (n * n - (w * w).sum(1)))))


def analyze(data, repeats=2000):
    compare = [
        ("F", "M"),
        ("F", "S"),
        ("heat", "M"),
        ("heat", "gaussian"),
        ("heat", "role"),
        ("heat", "shuffled"),
        ("role", "M"),
        ("D", "M"),
        ("frontal75", "M"),
    ]
    rng = np.random.default_rng(17304)
    wc, wt = weights(204, repeats, rng), weights(170, repeats, rng)
    out = []
    for model, x in data.items():
        a, _ = scores(x[:100], x[100:304], "profile")
        b, _ = scores(x[:100], x[304:], "profile")
        for rule, z, w in [("transfer", a, wc), ("roc", b, wt)]:
            est = {
                k: estimate(b[k], wt, thresholds(z[k], w, 10000))
                for k in sorted(set(sum(compare, ())))
            }
            for m, baseline in compare:
                arr = (est[m] - est[baseline]) * [100, 1e6]
                row = {
                    "encoder": model,
                    "rule": rule,
                    "method": m,
                    "base": baseline,
                    "draws": repeats,
                }
                for j, key in enumerate(("tar_pp", "far_ppm")):
                    lo, hi = np.quantile(arr[1:, j], [0.025, 0.975])
                    row.update({key: arr[0, j], key + "_lo": lo, key + "_hi": hi})
                out.append(row)
    return out


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("cache", type=Path)
    p.add_argument("output", type=Path)
    args = p.parse_args()
    write(args.output / "intervals.csv", analyze(load(args.cache)))
