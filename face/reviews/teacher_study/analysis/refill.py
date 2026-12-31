"""Rank cutoff for one maximum per enrollment, then the best k enrollments."""

import argparse
from math import comb, sqrt
from pathlib import Path

import numpy as np

from .benchmark import rates, write
from .caps import select_by_rank
from .certify import certified_k
from .cfp import load, views
from .moments import certificate, moment


def upper(m, n, k, delta=0.05):
    """m enrollment controls and n probes, all independent owners."""
    if not 0 < delta < 1 or not 0 <= k <= m + 1:
        raise ValueError("Invalid probability or rank")
    if k == 0:
        return 0.0

    def bound(p):
        return comb(k + p - 1, p) * moment(m, p, n)

    mu = bound(1)
    return min(
        1.0,
        mu + sqrt((bound(2) - mu**2) * (1 - delta) / delta),
        *[(bound(p) / delta) ** (1 / p) for p in range(1, 17)],
    )


def largest(m, n, alpha=1e-4, delta=0.05):
    if not 0 < alpha < 1 or not 0 < delta < 1 or min(m, n) < 1:
        raise ValueError("Invalid design")
    low, high = 0, m + 2
    while high - low > 1:
        k = (low + high) // 2
        if upper(m, n, k, delta) <= alpha:
            low = k
        else:
            high = k
    return low


def design():
    out = []
    for n in [102, 152, 200, 291, 500, 1000, 2000]:
        for alpha in [1e-4, 1e-3]:
            kg = certified_k(n, alpha, n=n)
            k = largest(n, n, alpha)
            out.append(
                {
                    "m": n,
                    "n": n,
                    "alpha": alpha,
                    "delta": 0.05,
                    "k_marginal": int(alpha * (n + 1) ** 2),
                    "k_global": kg,
                    "k_refill": k,
                    "global_bound": kg * certificate(n, n=n),
                    "refill_bound": upper(n, n, k),
                }
            )
    return out


def fixed_scores(data):
    a, b, q = views(data.z, "profile")
    x, y = (q @ v[:, None].swapaxes(-1, -2) for v in (a, b))
    c = (a * b).sum(-1)[:, None, None, :]
    m = (x + y) / np.sqrt(2 + 2 * c)
    yield "M", m
    yield "F", m - 0.1 * c + (x - y) ** 2 / (2 - 2 * c)


def run(panel):
    rows = []
    n = 152
    rng = np.random.default_rng(1501)
    orders = [np.arange(2 * n)]
    for _ in range(6):
        idx = rng.permutation(2 * n)
        orders.extend((idx, np.roll(idx, n)))
    for name, data in panel.items():
        for key, z in fixed_scores(data):
            for roster, order in enumerate(orders):
                u, v = order[:n], order[n:]
                blocks = [
                    (a[np.ix_(u, v)], a[304:, v], a[u, 304:], a[304:, 304:])
                    for draw in z
                    for a in draw
                ]
                for k in [2, 3, 23]:
                    series = [select_by_rank(*b, k) for b in blocks]
                    for rule in ("rect", "refill"):
                        decisions = np.stack([s[rule] for s in series])
                        if k == 2 and rule == "rect":
                            ref = decisions.diagonal(axis1=-2, axis2=-1)
                        bound = (
                            k * certificate(n, n=n)
                            if rule == "rect"
                            else upper(n, n, k)
                        )
                        rows.append(
                            dict(
                                encoder=name,
                                method=key,
                                roster=roster,
                                k=k,
                                rule=rule,
                                upper95=bound,
                                **rates(decisions, ref),
                            )
                        )
    return rows


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("cache", type=Path)
    p.add_argument("output", type=Path)
    args = p.parse_args()
    write(args.output / "refill_sizes.csv", design())
    write(args.output / "refill_pilot.csv", run(load(args.cache)))
