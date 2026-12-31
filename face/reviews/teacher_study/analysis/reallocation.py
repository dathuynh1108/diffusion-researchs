"""Paired identity resampling of a fixed template group on the CFP pilot."""

import argparse
from pathlib import Path

import numpy as np

from .benchmark import write
from .cfp import load, scores
from .intervals import thresholds, weights


def by_group(z, w, limits, group):
    n = z.shape[-1]
    slots = z.size // (n * n)
    column_count = group.reshape(slots, n).sum(0)
    exposures = w * (n - w)
    low = exposures @ column_count
    rest = exposures.sum(1) * slots - low
    if min(low.min(), rest.min()) <= 0:
        raise ValueError("No exposures")
    ids = np.flatnonzero((z > limits.min()) & ~np.eye(n, dtype=bool))
    r, c = ids // n % n, ids % n
    vals = z.ravel()[ids]
    is_low = group.reshape(slots, n)[ids // (n * n), c]
    nfa = (w[:, r] * w[:, c]) * (vals > limits[:, None])
    counts = nfa @ is_low.astype(int)
    total = nfa.sum(1)
    share = np.divide(counts, total, out=np.full(len(w), np.nan), where=total > 0)
    return np.column_stack(
        (counts / low * 1e6, (total - counts) / rest * 1e6, share * 100)
    )


def run(data, repeats=2000):
    rows = []
    rng = np.random.default_rng(17304)
    wc, wt = weights(204, repeats, rng), weights(170, repeats, rng)
    for name, x in data.items():
        a, ca = scores(x[:100], x[100:304], "profile")
        b, cb = scores(x[:100], x[304:], "profile")
        group = np.repeat(cb <= np.quantile(ca, 0.2), 3, axis=0)
        for rule, z, w in [("transfer", a, wc), ("roc", b, wt)]:
            v = {
                k: by_group(b[k], wt, thresholds(z[k], w, 10000), group)
                for k in ("M", "S", "F")
            }
            for k, base in [("F", "M"), ("S", "M"), ("F", "S")]:
                for col, metric in enumerate(("low_ppm", "other_ppm", "low_share_pp")):
                    diff = (v[k] - v[base])[:, col]
                    boot = diff[1:][np.isfinite(diff[1:])]
                    lo, hi = np.quantile(boot, [0.025, 0.975])
                    rows.append(
                        {
                            "encoder": name,
                            "rule": rule,
                            "score": k,
                            "base": base,
                            "metric": metric,
                            "delta": diff[0],
                            "lo": lo,
                            "hi": hi,
                            "valid": len(boot),
                            "draws": repeats,
                        }
                    )
    return rows


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("cache", type=Path)
    p.add_argument("output", type=Path)
    args = p.parse_args()
    write(args.output / "reallocation.csv", run(load(args.cache)))
