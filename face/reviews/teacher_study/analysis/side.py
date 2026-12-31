"""Exploratory paired orientation experiment, keeping every comparison in memory."""

import argparse
from pathlib import Path

import numpy as np

from .benchmark import cutoff, rates, write
from .cfp import load, unit
from .geometry import paired_ci, repeat


def arrange(data):
    sign = data.yaw[:, 10:] > 0
    ix = np.where(sign.sum(1) == 2)[0]
    order = sign[ix].argsort(axis=1, kind="stable") + 10
    return (
        data.z[ix, :10],
        np.take_along_axis(data.z[ix], order[..., None], axis=1),
        np.take_along_axis(data.yaw[ix], order, axis=1),
    )


def matrices(data):
    front, side, angle = arrange(data)
    f = front[:, 0]
    len(f)
    outputs = {}
    for negative_slot in (0, 1):
        for r in (2, 3):
            a, b = side[:, negative_slot], side[:, r]
            values = {}
            for j, near, far in [(1 - negative_slot, a, b), (5 - r, b, a)]:
                q = side[:, j]
                # Each query's estimated yaw is compared against all candidate views.
                delta = (
                    angle[:, j, None, None] - angle[:, [negative_slot, r]][None, :, :]
                )
                weights = np.exp(-0.5 * (delta / 45) ** 2)
                weights = weights / weights.sum(-1, keepdims=True)
                wa, wb = weights[..., 0], weights[..., 1]
                qa, qb, qf = q @ a.T, q @ b.T, q @ f.T
                den = (
                    1
                    + wa**2
                    + wb**2
                    + 2
                    * (
                        wa * (f * a).sum(1)
                        + wb * (f * b).sum(1)
                        + wa * wb * (a * b).sum(1)
                    )
                )
                for label, temp in {
                    "F": f,
                    "FF": f + front[:, 1],
                    "PP": a + b,
                    "FP_same": f + near,
                    "FP_opposite": f + far,
                    "FPP": f + a + b,
                    "FPP_same2": f + a + b + near,
                    "FPP_opposite2": f + a + b + far,
                    "P_same": near,
                    "P_opposite": far,
                }.items():
                    values.setdefault(label, []).append(q @ unit(temp).T)
                values.setdefault("yaw_soft", []).append(
                    (qf + wa * qa + wb * qb) / np.sqrt(den)
                )
            for k, v in values.items():
                outputs.setdefault(k, []).append(np.stack(v))
    return {k: np.stack(v) for k, v in outputs.items()}


def continuous(z):
    raw = z["P_same"] - z["P_opposite"]
    mean = z["PP"]
    n = mean.shape[-1]
    idx = np.arange(n)
    near = np.where(np.eye(n), -np.inf, mean).argmax(-1)
    best = np.take_along_axis(raw, near[..., None], axis=-1)[..., 0]
    g = raw[..., idx, idx]
    neg = raw[..., ~np.eye(n, dtype=bool)].reshape(*g.shape, n - 1).mean(-1)
    gap = g - best
    match = (g[:, 0] + g[:, 1]) / 2
    rng = np.random.default_rng(632)
    samples = rng.integers(0, n, (4000, n))
    for key, v in {
        "same_minus_opposite": g,
        "other_delta": neg,
        "hardest_delta": best,
        "diagonal_net_of_other": g - neg,
        "diagonal_net_of_hardest": gap,
        "higher_genuine": (g > 0).astype(float),
        "paired_order": (match > 0).astype(float),
    }.items():
        per_owner = v.reshape(-1, n).mean(0)
        ci = np.quantile(per_owner[samples].mean(1), [0.025, 0.975])
        yield {
            "measure": key,
            "n": n,
            "value": per_owner.mean(),
            "lo": ci[0],
            "hi": ci[1],
        }


def radial(data):
    """Project with independent front-only centroids for each half, without sharing a pole."""
    front, side, _ = arrange(data)
    n = len(side)
    rng = np.random.default_rng(1109)
    w = rng.multinomial(n, np.ones(n) / n, 4000).astype(float)
    for key in ("even", "odd"):
        pairs = []
        for mode in ("real", "placebo"):
            u = []
            for h in (0, 1):
                loc = unit(front[:, 6 + 2 * h : 8 + 2 * h].mean(1))
                left, right = (
                    (side[:, h], side[:, h + 2])
                    if mode == "real"
                    else (front[:, 2 + 2 * h], front[:, 3 + 2 * h])
                )
                vec = (
                    (left + right) / 2 - front[:, h]
                    if key == "even"
                    else (right - left) / 2
                )
                u.append(vec - (vec * loc).sum(-1, keepdims=True) * loc)
            a, b = repeat(*u)
            pairs.append((a - b, paired_ci(*u, w)))
        d = pairs[0][0] - pairs[1][0]
        lo, hi = np.quantile(pairs[0][1] - pairs[1][1], [0.025, 0.975])
        yield {
            "measure": "projected_" + key + "_net",
            "n": n,
            "value": d,
            "lo": lo,
            "hi": hi,
        }


def run(panel):
    decisions, measures = [], []
    for model, full in panel.items():
        data = full[100:]
        z = matrices(data)
        measures.extend(
            dict(encoder=model, **r) for r in [*continuous(z), *radial(data)]
        )
        cal = matrices(full[:100])
        for den in (10000, 1000):
            for rule, src in (("roc", z), ("transfer", cal)):
                base = z["FPP"] > cutoff(src["FPP"], den)
                for name, s in z.items():
                    t = cutoff(src[name], den)
                    ok = s > t
                    correct = np.diagonal(s, axis1=-2, axis2=-1)
                    nearest = np.where(np.eye(s.shape[-1]), -np.inf, s).max(-1)
                    decisions.append(
                        dict(
                            encoder=model,
                            denom=den,
                            rule=rule,
                            method=name,
                            threshold=t,
                            cal_neg=src[name].size - 8 * src[name].shape[-1],
                            mean_margin=float((correct - nearest).mean()),
                            rank1=int((correct > nearest).sum()),
                            **rates(ok, np.diagonal(base, axis1=-2, axis2=-1)),
                        )
                    )
    return decisions, measures


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("cache", type=Path)
    p.add_argument("output", type=Path)
    args = p.parse_args()
    d, m = run(load(args.cache))
    write(args.output / "side.csv", d)
    write(args.output / "repeat.csv", m)
