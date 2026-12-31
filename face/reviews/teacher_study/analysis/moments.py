"""Extreme-rank risk, with a fresh pair and a fixed pairwise score function."""

import argparse
from math import comb, sqrt
from pathlib import Path

import numpy as np

from .benchmark import rates, write
from .cfp import load


def moment(m, p, n=None):
    if m < 1 or p < 1 or (n is not None and n < 1):
        raise ValueError("Positive integers only")
    if n is None:
        return 1 / comb(m + 2 * p, 2 * p)
    return 1 / (comb(m + p, p) * comb(n + p, p))


def certificate(m, delta=0.05, n=None):
    if not 0 < delta < 1:
        raise ValueError("Expected confidence parameter in (0,1)")
    mean = moment(m, 1, n)
    second = moment(m, 2, n)
    cantelli = mean + sqrt((1 - delta) / delta * (second - mean**2))
    return min(
        1.0, cantelli, *[(moment(m, p, n) / delta) ** (1 / p) for p in range(1, 17)]
    )


def theory():
    rows = []
    rng = np.random.default_rng(20119)
    for case in ("symmetric", "rectangle"):
        for m in (102, 140, 145, 198, 199, 204, 291, 298, 299, 304, 461, 462):
            n = None if case == "symmetric" else m
            u = -np.expm1(np.log(rng.random(200000)) / m)
            v = u if n is None else -np.expm1(np.log(rng.random(len(u))) / n)
            risk = u * v
            rows.append(
                {
                    "design": case,
                    "m": m,
                    "draws": len(risk),
                    "risk_mean": moment(m, 1, n),
                    "simulated_mean": risk.mean(),
                    "second": moment(m, 2, n),
                    "simulated_second": np.mean(risk**2),
                    "upper95": certificate(m, 0.05, n),
                    "additive_tail_mc": (risk > 1e-4).mean(),
                    "additive_tail_exact": (1 - 0.01) ** m if n is None else None,
                }
            )
    return rows


def simulate_interaction():
    """Uniform circle, similarity minus shortest arc. Integrate exactly by circular gaps."""
    rng = np.random.default_rng(16371)
    rows = []
    for m in (1, 2, 10, 140, 204, 304, 462):
        # For trial separation h smaller than the minimum calibration gap,
        # both endpoints must be in one gap, giving feasible length (gap-3h)+.
        accum = []
        for _ in range(40):
            gap = rng.dirichlet(np.ones(m), size=1000)
            t = np.minimum(gap / 3, gap.min(1, keepdims=True))
            accum.append((2 * gap * t - 3 * t * t).sum(1))
        v = np.concatenate(accum)
        rows.append(
            {
                "m": m,
                "trials": len(v),
                "risk_mean": moment(m, 1),
                "risk_mc": v.mean(),
                "second_max": moment(m, 2),
                "second_mc": np.mean(v * v),
                "q95_mc": np.quantile(v, 0.95),
                "upper95": certificate(m),
                "tail_mc": (v > 1e-4).mean(),
            }
        )
    return rows


def max_rules(c, x, y):
    controls = c @ c.T
    np.fill_diagonal(controls, -np.inf)
    t = x @ y.T
    fixed = t > controls.max()
    gated = fixed & (t > (x @ c.T).max(1)[:, None]) & (t > (c @ y.T).max(0))
    return fixed, gated


def pilot(panel):
    out = []
    for name, views in panel.items():
        z = views.z[:, 10:]
        for m in (145, 204, 304):
            all_masks = [
                max_rules(z[:m, i], z[304:, i], z[304:, (i + 1) % 4]) for i in range(4)
            ]
            fixed, ranked = (np.stack(a) for a in zip(*all_masks, strict=True))
            for key, a in [("cal_max", fixed), ("augmented", ranked)]:
                out.append(
                    dict(
                        encoder=name,
                        m=m,
                        rule=key,
                        **rates(a, np.diagonal(fixed, axis1=-2, axis2=-1)),
                    )
                )
    return out


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("cache", type=Path)
    p.add_argument("output", type=Path)
    args = p.parse_args()
    write(args.output / "moments.csv", theory())
    write(args.output / "circle.csv", simulate_interaction())
    write(args.output / "sym_pilot.csv", pilot(load(args.cache)))
