"""Shared photo logits and a null alternative for an unlabeled reference bank."""

from math import log

import numpy as np
from scipy.optimize import minimize

from .cfp import unit


def _features(x, refs):
    x, refs = np.asarray(x, dtype=np.float64), np.asarray(refs, dtype=np.float64)
    if x.ndim != 2 or refs.ndim != 2 or x.shape[1] != refs.shape[1] or not len(refs):
        raise ValueError("Expected compatible feature matrices and a nonempty bank")
    scores = unit(x) @ unit(refs).T
    best = scores.max(1)
    second = np.partition(scores, -2, axis=1)[:, -2] if len(refs) > 1 else best
    return scores, np.column_stack((best, second))


def _normalize(logits):
    # The null logit is zero. Normalize the photo logits in place.
    peak = np.maximum(0.0, logits.max(1))
    logits -= peak[:, None]
    np.exp(logits, out=logits)
    null = np.exp(-peak)
    total = logits.sum(1) + null
    logits /= total[:, None]
    return null / total, peak + np.log(total)


def fit(batches) -> dict:
    """Minimize row-mean cross entropy plus 0.01 ridge on standardized slopes.

    Input batches contain queries, references, and a boolean match matrix.
    Each present query divides its target mass equally among its true photos.
    A missing query assigns all mass to null. Only coefficients leave this fit.
    """
    blocks = []
    for x, refs, target in batches:
        scores, top = _features(x, refs)
        target = np.asarray(target)
        if target.shape != scores.shape or target.dtype != bool or not len(scores):
            raise ValueError("Expected a nonempty query-by-reference boolean target")
        counts = target.sum(1)
        matched = np.einsum("ij,ij->i", scores, target) / np.maximum(counts, 1)
        blocks.append((scores, top, counts > 0, matched))
    if not blocks:
        raise ValueError("Need at least one training batch")

    # Each query has weight one, including when banks have different widths.
    rows = np.vstack([np.column_stack((s.mean(1), t)) for s, t, _, _ in blocks])
    n = len(rows)
    center = rows.mean(0)
    variance = rows.var(0)
    variance[0] += sum(s.var(1).sum() for s, *_ in blocks) / n
    scale = np.sqrt(np.maximum(variance, 1e-12))

    # The target-weighted logit sum is linear. Precompute its sufficient
    # statistics instead of materializing a dense target every optimizer step.
    prepared = []
    truth = np.zeros(4)
    offset = 0.0
    for scores, top, present, matched in blocks:
        scores -= center[0]
        scores /= scale[0]
        shared = np.column_stack((np.ones(len(top)), (top - center[1:]) / scale[1:]))
        truth[0] += ((matched[present] - center[0]) / scale[0]).sum()
        truth[1:] += shared[present].sum(0)
        log_size = log(scores.shape[1])
        offset += present.sum() * log_size
        prepared.append((scores, shared, log_size))

    def objective(coef):
        loss = offset - truth @ coef
        grad = -truth
        for scores, shared, log_size in prepared:
            logits = coef[0] * scores
            logits += (shared @ coef[1:] - log_size)[:, None]
            null, normalizer = _normalize(logits)
            loss += normalizer.sum()
            grad[0] += np.einsum("ij,ij->", scores, logits)
            grad[1:] += shared.T @ (1 - null)
        penalty = 0.01 * coef
        penalty[1] = 0.0
        return loss / n + 0.5 * (coef @ penalty), grad / n + penalty

    # A finite intercept also covers all-present or all-absent training sets.
    result = minimize(
        objective,
        np.zeros(4),
        method="L-BFGS-B",
        jac=True,
        bounds=[(None, None), (-30, 30), (None, None), (None, None)],
        options={"gtol": 1e-8, "ftol": 1e-12},
    )
    if not result.success or not np.isfinite(result.x).all():
        raise RuntimeError(result.message)
    slopes = result.x[[0, 2, 3]] / scale
    return {
        "intercept": float(result.x[1] - center @ slopes),
        "cosine": float(slopes[0]),
        "best": float(slopes[1]),
        "second": float(slopes[2]),
    }


def predict(model, x, refs) -> np.ndarray:
    """Return float64 photo probabilities followed by P(null), one row per query."""
    scores, top = _features(x, refs)
    # With indistinguishable photos, adding copies should not inflate the odds
    # of presence. New distractors can still change the order statistics.
    bias = model["intercept"] - log(scores.shape[1])
    shared = bias + top @ np.array([model["best"], model["second"]])
    logits = model["cosine"] * scores + shared[:, None]
    null, _ = _normalize(logits)
    return np.column_stack((logits, null))
