"""A paired tangent diagnostic using disjoint views and a fixed external pole."""

import argparse
from pathlib import Path

import numpy as np

from .benchmark import write
from .cfp import load, unit


def residuals(x, base, pole):
    u = unit(x - (base * x).sum(-1, keepdims=True) * base)
    div = 1 + (base * pole).sum(-1, keepdims=True)
    if np.any(div <= 1e-10):
        raise ValueError("No canonical transport at antipode")
    return u - (u * pole).sum(-1, keepdims=True) * (base + pole) / div


def parts(t):
    a, b = t[:, 0], t[:, 1]
    return (a + b) / 2, (a - b) / 2


def repeat(x, y):
    gram = x @ y.T
    same = gram.diagonal()
    other = (gram.sum() - same.sum()) / (len(same) * (len(same) - 1))
    return float(same.mean()), float(other)


def paired_ci(x, y, w):
    # Paired bootstrap re-estimates both means, omitting same-owner copies from controls.
    n = len(x)
    gram = x @ y.T
    same = gram.diagonal()
    other = ((w @ gram) * w).sum(1) - (w**2) @ same
    denom = n**2 - (w**2).sum(1)
    return w @ same / n - other / denom


def describe(z, pole, fake=False):
    # Within a half, order by sign, or use two preselected frontal placebo slots.
    result = []
    for h in (0, 1):
        lr = z[:, 2 + 2 * h : 4 + 2 * h] if fake else z[:, [10 + h, 12 + h]]
        ref = z[:, h, None, :]
        result.append(parts(residuals(lr, ref, pole)))
    return list(zip(*result, strict=True))


def analysis(panel):
    rows = []
    for model, views in panel.items():
        pole = unit(views.z[:100, :10].mean((0, 1)))
        data = views[100:]
        sign = data.yaw[:, 10:] > 0
        ok = sign.sum(1) == 2
        z = data.z[ok].copy()
        z[:, 10:] = np.take_along_axis(
            z[:, 10:], sign[ok].argsort(axis=1, kind="stable")[..., None], axis=1
        )
        rng = np.random.default_rng(1479)
        n = len(z)
        w = rng.multinomial(n, np.ones(n) / n, 4000).astype(float)
        estimates = {}
        for fake in [False, True]:
            for key, (x, y) in zip(
                ("even", "odd"), describe(z, pole, fake), strict=True
            ):
                label = ("placebo_" if fake else "") + key
                same, other = repeat(x, y)
                samples = paired_ci(x, y, w)
                estimates[label] = (same, other, samples)
                if key == "odd" and not fake:
                    # A simultaneous sign reversal leaves the dot unchanged.
                    rev = repeat(x, -y)
                    if not np.allclose(rev, [-same, -other]):
                        raise ArithmeticError("sign")
                    estimates["reversed_B"] = (*rev, -samples)
        for k, control in [
            ("even", "placebo_even"),
            ("odd", "placebo_odd"),
            ("even", "odd"),
        ]:
            estimates[k + "-minus-" + control] = tuple(
                u - v for u, v in zip(estimates[k], estimates[control], strict=True)
            )
        for label, (same, other, boot) in estimates.items():
            lo, hi = np.quantile(boot, [0.025, 0.975])
            rows.append(
                {
                    "encoder": model,
                    "identities": n,
                    "contrast": label,
                    "own": same,
                    "others": other,
                    "delta": same - other,
                    "lo": lo,
                    "hi": hi,
                }
            )
    return rows


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("cache", type=Path)
    p.add_argument("output", type=Path)
    args = p.parse_args()
    write(args.output / "geometry.csv", analysis(load(args.cache)))
