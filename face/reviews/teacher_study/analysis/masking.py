"""Matched marginal reference coverage, different joint coverage. MASK_PLAN.md."""

from argparse import ArgumentParser
from pathlib import Path

import numpy as np

from .benchmark import cutoff, rates, write
from .cfp import load
from .gallery import matched, roster
from .learn_cohort import _fit_logit
from .support import measures, prepare

TRAIN_CASES = {
    "full": ("full",),
    "endpoints": ("full", "external"),
    "halves": ("half", "complement"),
}
WIDTHS = {"support": 3, "local": 6, "h2": 7, "h3": 8}


def settings(n):
    half = np.arange(n) < n // 2
    full = np.ones(n, dtype=bool)
    return {"full": full, "half": half, "complement": ~half, "external": ~full}


def features(z, donors, mask, limit):
    table, _ = roster(z, donors, mask)
    prepared = prepare(z, donors, mask)
    x, mu, _, second = prepared
    s, side = measures(prepared, limit)
    raw = s["cosine"]
    fields = [
        raw,
        np.broadcast_to(second[:4, None, :, None], raw.shape),
        np.broadcast_to(second[None, 4:, None, :], raw.shape),
        mu[:4, None] @ x[None, 4:].swapaxes(-1, -2),
        x[:4, None] @ mu[None, 4:].swapaxes(-1, -2),
        table["centroid"],
        np.log1p(table["h2"]),
        np.log1p(table["h3"]),
    ]
    plain = {
        "cosine": raw,
        "only_f": s["only_f"],
        "cross": (s["only_p"] + s["only_f"]) / 2,
        "centroid": table["centroid"],
    }
    return np.stack(fields, -1), plain, side == 3


def train(train_fields):
    heads = {}
    for scheme, names in TRAIN_CASES.items():
        z = np.concatenate([train_fields[k] for k in names])
        labels = np.broadcast_to(np.eye(z.shape[-2], dtype=bool), z.shape[:-1]).ravel()
        for kind, d in WIDTHS.items():
            x = z[..., :d].reshape(-1, d)
            heads[scheme + "_" + kind] = _fit_logit(x, labels, 0)
    return heads


def predict(field, heads):
    x, base, gate = field
    scores = dict(base)
    for method, (bias, w) in heads.items():
        scores[method] = x[..., : len(w)] @ w + bias
    return scores, gate


def assess(cal, test, mask, denom):
    scores, gate = test
    cuts = {
        k: {name: cutoff(c[k], denom) for name, (c, _) in cal.items()} for k in scores
    }
    counts = mask[:, None].astype(int) + mask[None, :]
    neg = ~np.eye(len(mask), dtype=bool)
    for rule in ("worst_cal", "transfer", "roc"):

        def threshold(k, rule=rule):
            if rule == "roc":
                return cutoff(scores[k], denom)
            if rule == "transfer":
                return cuts[k]["full"]
            return max(cuts[k].values())

        direct = scores["cosine"] > threshold("cosine")
        ref = np.diagonal(direct, axis1=-2, axis2=-1)
        for method, z in scores.items():
            t = threshold(method)
            a = z > t
            if method == "centroid":
                if rule == "roc":
                    a, t = matched(z, gate, direct)
                else:
                    a = np.where(gate, a, direct)
            error = (a & neg).sum(axis=(0, 1))
            yield {
                "method": method,
                "denom": denom,
                "rule": rule,
                "threshold": t,
                **rates(a, ref),
                **{f"fa_cov{i}": int(error[counts == i].sum()) for i in range(3)},
            }


def run_one(z):
    fit, aux, cal, donors, test, out = np.split(z, 6)
    masks = settings(len(fit))
    # No calibration-derived variable enters the fitted fields.
    heads = train({k: features(fit, aux, m, 0.0)[0] for k, m in masks.items()})
    ext = prepare(cal, donors, masks["external"])[-1].ravel()
    limit = np.sort(ext)[-(len(ext) // 100) - 1]
    ref = {k: predict(features(cal, donors, m, limit), heads) for k, m in masks.items()}
    for name, mask in masks.items():
        obs = predict(features(test, out, mask, limit), heads)
        for denom in (1000, 10000):
            for row in assess(ref, obs, mask, denom):
                yield {"coverage": name, **row}


def run(panel):
    rng = np.random.default_rng(18071)
    for trial in range(10):
        idx = rng.permutation(474)
        for name, data in panel.items():
            for row in run_one(data.z[idx]):
                yield {"trial": trial, "encoder": name, **row}
            print(trial, name, flush=True)


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("cache", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    write(args.output / "masking.csv", list(run(load(args.cache))))
