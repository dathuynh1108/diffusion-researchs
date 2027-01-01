"""Paired two-light verification with balanced per-camera marginals."""

import numpy as np

from .image_verify import _draws

STRATA = ("same", "cross", "all")
MEASURES = ("tar", "fmr", "roc", "log_tar", "separation")


def split(x):
    order = np.random.default_rng(7842).permutation(len(x))
    half = len(x) // 2
    return x[order[:half]], x[order[half:]]


def _scores(x):
    x = np.asarray(x, dtype=np.float64)
    if x.ndim != 4 or x.shape[1:3] != (2, 5) or len(x) < 2:
        raise ValueError("Expected [owners,2,5,d] aligned vectors")
    norms = np.linalg.norm(x, axis=3, keepdims=True)
    if not np.allclose(norms, 1, rtol=0, atol=1e-6):
        raise ValueError("Expected unit vectors")
    a, b = (side.reshape(-1, x.shape[-1]) for side in (x / norms).transpose(1, 0, 2, 3))
    # Every ordered pair has exactly 25 comparisons across the two lighting sets.
    return (
        np.clip(a @ b.T, -1, 1)
        .reshape(len(x), 5, len(x), 5)
        .transpose(0, 2, 1, 3)
        .reshape(len(x), len(x), 25)
    )


def _tail(scores, w, lower=1.0):
    """Keep enough ordered negatives for ROC budgets and all transferred cuts."""
    n, _, k = scores.shape
    left, right = np.where(~np.eye(n, dtype=bool))
    neg = scores[left, right].ravel()
    total = k * (n * n - (w * w).sum(1))
    if np.any(total <= 0):
        raise ValueError("Each draw must include two distinct people")
    order = np.argsort(-neg)
    keep = max(64, int(total[0] // 500), int(np.count_nonzero(neg > lower)))
    while True:
        idx = order[:keep]
        i, j = left[idx // k], right[idx // k]
        if np.all((w[:, i] * w[:, j]).sum(1) > total // 1000):
            return neg[idx], i, j, total
        keep *= 2


def _calibrate(scores, w):
    tail, i, j, total = _tail(scores, w)
    cuts = np.empty(len(w))
    for r, weights in enumerate(w):
        count = (weights[i] * weights[j]).cumsum()
        cuts[r] = tail[count.searchsorted(total[r] // 1000, side="right")]
    return cuts


def _stratum(scores, w, cuts):
    n, _, k = scores.shape
    pos = scores[np.arange(n), np.arange(n)].ravel()
    tail, i, j, total = _tail(scores, w, lower=cuts.min())
    # A positive equal to the first excluded negative is rejected.
    ranks = np.searchsorted(-tail, -pos, side="right")
    accepted = np.searchsorted(-tail, -cuts, side="left")
    out = {name: np.empty(len(w)) for name in MEASURES}
    first = scores.sum(axis=2)
    second = (scores * scores).sum(axis=2)
    np.fill_diagonal(first, 0)
    np.fill_diagonal(second, 0)
    weights_float = w.astype(float)
    mean = ((weights_float @ first) * weights_float).sum(1) / total
    square = ((weights_float @ second) * weights_float).sum(1) / total
    sigma = np.sqrt(np.maximum(square - mean**2, 0))
    if np.any(sigma <= 0):
        raise ValueError("No impostor variation")
    prefix = np.zeros(len(tail) + 1, dtype=np.int64)
    for r, weights in enumerate(w):
        np.cumsum(weights[i] * weights[j], out=prefix[1:])
        mass = np.repeat(weights, k)
        above = prefix[ranks]
        out["tar"][r] = (mass @ (pos > cuts[r])) / (n * k)
        out["fmr"][r] = prefix[accepted[r]] / total[r]
        out["roc"][r] = (mass @ (above <= total[r] // 1000)) / (n * k)
        credit = -np.log10(np.clip(1000 * above / total[r], 0.1, 1.0))
        out["log_tar"][r] = (mass @ credit) / (n * k)
        out["separation"][r] = (mass @ pos / (n * k) - mean[r]) / sigma[r]
    return out


def evaluate(val, test, reps=2000, seed=7843):
    """Fractional rates for one fixed model. Index zero is the observed statistic."""
    if val.shape[-1] != test.shape[-1] or reps < 0:
        raise ValueError("Invalid verification design")
    calibration, check = _scores(val), _scores(test)
    v, t = _draws(len(val), len(test), reps, seed, 5)
    cuts = _calibrate(calibration, v)
    same = np.eye(5, dtype=bool).ravel()
    groups = {"same": check[:, :, same], "cross": check[:, :, ~same], "all": check}
    results = {key: _stratum(s, t, cuts) for key, s in groups.items()}
    results["cross_minus_same"] = {
        key: results["cross"][key] - results["same"][key] for key in MEASURES
    }
    return cuts, results
