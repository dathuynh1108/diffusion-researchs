"""Exploratory cross-identity adaptation vs real additional enrollment views."""

import argparse
from pathlib import Path

import numpy as np

from .benchmark import cutoff, rates, write
from .cfp import load, unit


def fit_heads(z):
    # Each owner contributes weight one in total.
    x = z[:, :8].reshape(-1, z.shape[-1])
    center = x.mean(0)
    a = x - center
    p = z[:, 10:12].mean(1).repeat(8, axis=0)
    f = z[:, 8:10].mean(1).repeat(8, axis=0)
    inverse = np.linalg.solve(a.T @ a + 8 * np.eye(a.shape[-1]), a.T)
    out = {}
    for key, y in {
        "front": f - x,
        "profile": p - x,
        "wrong": np.roll(p, 8, axis=0) - x,
        "difference": p - f,
    }.items():
        out[key] = (center, inverse @ (y - y.mean(0)), y.mean(0))
    return out


def matrices(z, heads):
    x = z[:, :4].swapaxes(0, 1)
    p = z[:, 10:].swapaxes(0, 1)

    def score(b):
        return p[None, ...] @ unit(b)[:, None].swapaxes(-1, -2)

    shared = {"baseline": score(x), "constant": score(x + heads["profile"][-1])}
    for name, (center, w, b) in heads.items():
        shared[name] = score(x + (x - center) @ w + b)
    yield "linear", shared
    extra = {"baseline": [], "add_front": [], "add_profile": []}
    for start in [10, 12]:
        ps = z[:, start : start + 2].sum(1)
        fs = z[:, 8:10].sum(1)
        probe = p[2:] if start == 10 else p[:2]
        for key, enroll in [
            ("baseline", x),
            ("add_front", x + fs),
            ("add_profile", x + ps),
        ]:
            extra[key].append(probe[None, ...] @ unit(enroll)[:, None].swapaxes(-1, -2))
    yield "extra", {key: np.concatenate(vals, axis=1) for key, vals in extra.items()}


def run(panel):
    rows = []
    for model, views in panel.items():
        z = views.z
        heads = fit_heads(z[:100])
        cal = dict(matrices(z[100:304], heads))
        for case, b in matrices(z[304:], heads):
            for rule, source in [("roc", b), ("transfer", cal[case])]:
                for den in (10000, 1000):
                    ref = np.diagonal(b["baseline"], axis1=-2, axis2=-1) > cutoff(
                        source["baseline"], den
                    )
                    for key, s in b.items():
                        t = cutoff(source[key], den)
                        true = np.diagonal(s, axis1=-2, axis2=-1)
                        best = np.where(np.eye(s.shape[-1]), -np.inf, s).max(-1)
                        rows.append(
                            dict(
                                encoder=model,
                                case=case,
                                rule=rule,
                                denom=den,
                                method=key,
                                avg_true=true.mean(),
                                avg_nearest=best.mean(),
                                margin=(true - best).mean(),
                                threshold=t,
                                **rates(s > t, ref),
                            )
                        )
    return rows


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("cache", type=Path)
    p.add_argument("output", type=Path)
    args = p.parse_args()
    write(args.output / "transfer.csv", run(load(args.cache)))
