"""Frozen role-specific cohort normalization on single F vs single P trials."""

import numpy as np
from scipy.optimize import minimize
from scipy.special import expit

from .benchmark import cutoff, rates
from .cfp import unit


def _stats(scores):
    top = np.partition(scores, -10, axis=-1)[..., -10:]
    return np.stack(
        (scores.mean(-1), scores.std(-1), top.mean(-1), top.std(-1)), axis=-1
    )


def _leave_two_out(scores):
    """For fit pair (i,j), remove both owners. On diagonal remove i and its successor."""
    n = len(scores)
    i, j = np.indices((n, n))
    other = np.where(i == j, (i + 1) % n, j)
    owners = np.arange(n)
    keep = (owners != i[..., None]) & (owners != other[..., None])
    return _stats(
        np.broadcast_to(scores[:, None], keep.shape)[keep].reshape(n, n, n - 2)
    )


def _fit_logit(x, same, tilt):
    # Equal class mass. Fixed cosine tilt within the negative class only.
    w = np.ones(len(x))
    neg = x[~same, 0]
    w[~same] = np.exp(tilt * (neg - neg.max()))
    w[~same] *= same.sum() / w[~same].sum()
    w /= w.sum()
    # Fit an intercept, then express the score in the original feature coordinates.
    center = x.mean(0)
    scale = x.std(0).clip(min=1e-8)
    design = np.column_stack((np.ones(len(x)), (x - center) / scale))
    y = same.astype(float)

    def objective(b):
        s = design @ b
        reg = 0.01 * b
        reg[0] = 0
        loss = w @ (np.logaddexp(0, s) - y * s) + 0.5 * (reg @ b)
        return loss, design.T @ (w * (expit(s) - y)) + reg

    result = minimize(objective, np.zeros(design.shape[1]), jac=True, method="L-BFGS-B")
    if not result.success:
        raise RuntimeError(result.message)
    coef = result.x[1:] / scale
    return result.x[0] - center @ coef, coef


def fit(z):
    """Only the first 100 fit owners may contribute to centroids or classifier."""
    if z.shape[:2] != (100, 14):
        raise ValueError("Expected 100 fit owners and 14 views")
    front = unit(z[:, :4].swapaxes(0, 1))
    profile = z[:, 10:14].swapaxes(0, 1)
    bank = unit(front.mean(0)), unit(profile.mean(0))
    # 16 draws, every pair exactly once per draw. Cohort features exclude both
    # endpoints, including the other person's unused pictures in that draw.
    p_stats = [_leave_two_out(p @ bank[0].T) for p in profile]
    f_stats = [_leave_two_out(f @ bank[1].T).swapaxes(0, 1) for f in front]
    x = np.stack(
        [
            np.concatenate(((p @ f.T)[..., None], a, b), axis=-1)
            for f, b in zip(front, f_stats, strict=True)
            for p, a in zip(profile, p_stats, strict=True)
        ]
    ).reshape(-1, 9)
    same = np.tile(np.eye(len(z), dtype=bool).ravel(), 16)
    return bank, {
        name: _fit_logit(x, same, tilt)
        for name, tilt in (("logit", 0), ("hard_logit", 25))
    }


def score(probes, gallery, model):
    """Single-trial scores, vectorized over arbitrary probe and gallery sets."""
    (front, profile), heads = model
    gallery = unit(gallery)
    s = probes @ gallery.T
    a = _stats(probes @ front.T)[:, None, :]
    b = _stats(gallery @ profile.T)[None, :, :]

    def standardize(stats, k):
        return (s - stats[..., k]) / np.maximum(1e-6, stats[..., k + 1])

    out = {
        "baseline": s,
        "snorm": 0.5 * (standardize(a, 0) + standardize(b, 0)),
        "asnorm10": 0.5 * (standardize(a, 2) + standardize(b, 2)),
        "csls10": 2 * s - a[..., 2] - b[..., 2],
    }
    for name, (bias, w) in heads.items():
        out[name] = bias + w[0] * s + (a @ w[1:5]) + (b @ w[5:9])
    return out


def matrices(z, model):
    n, _, d = z.shape
    gallery = z[:, :4].swapaxes(0, 1).reshape(-1, d)
    probes = z[:, 10:14].swapaxes(0, 1).reshape(-1, d)
    return {
        key: s.reshape(4, n, 4, n).transpose(2, 0, 1, 3)
        for key, s in score(probes, gallery, model).items()
    }


def run(panel):
    rows = []
    for encoder, views in panel.items():
        z = views.z
        if z.shape[:2] != (474, 14):
            raise ValueError("Expected the locked roster of 474 owners and 14 views")
        model = fit(z[:100])
        cal = matrices(z[100:304], model)
        test = matrices(z[304:], model)
        for rule, source in (("roc", test), ("transfer", cal)):
            for denom in (10000, 1000):
                ref = test["baseline"].diagonal(axis1=-2, axis2=-1) > cutoff(
                    source["baseline"], denom
                )
                for method, s in test.items():
                    t = cutoff(source[method], denom)
                    rows.append(
                        dict(
                            encoder=encoder,
                            case="single",
                            rule=rule,
                            denom=denom,
                            method=method,
                            threshold=t,
                            **rates(s > t, ref),
                        )
                    )
    return rows
