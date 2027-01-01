"""Matched ROC statistics for single-image verification on a fixed owner panel."""

import numpy as np

from .cluster_ci import _owner_weights, _tail


def summarize(s, *, reps=0, seed=7513):
    """Return mean TAR over log FMR [1e-4, 1e-3] and both endpoint TARs.

    Larger scores win. Each [slot, n, n] diagonal contains genuine comparisons.
    Index zero is the point estimate. Remaining entries are owner bootstraps
    conditional on the scores. Reuse the seed for an identical owner ordering.

    For genuine score y, let m count negatives scoring >= y and N count all
    negatives, both weighted. At budget floor(u*N), y beats the first excluded
    negative iff m <= floor(u*N). Its log-integrated credit is therefore
    -log10(clip(1000*m/N, 0.1, 1)). No ROC grid or tie interpolation is needed.
    """
    s = np.asarray(s, dtype=float)
    if s.ndim != 3 or not len(s) or s.shape[1] != s.shape[2] or s.shape[1] < 2:
        raise ValueError("Expected [slot,n,n] scores and at least two owners")
    if not np.isfinite(s).all():
        raise ValueError("Expected finite scores")
    if not isinstance(reps, (int, np.integer)) or reps < 0:
        raise ValueError("Expected a nonnegative integer number of bootstrap draws")

    slots, n, _ = s.shape
    w, _ = _owner_weights(n, reps, seed)
    total = slots * (n * n - (w * w).sum(1))
    pos = s.diagonal(axis1=1, axis2=2).ravel()
    result = {key: np.empty(len(w)) for key in ("log_tar", "tar_1000", "tar_10000")}

    length = min(total[0], 2 * (total[0] // 1000) + 64)
    waiting = np.arange(len(w))
    while len(waiting):
        scores, (_, i, j) = _tail(s, length)
        rank = np.searchsorted(-scores, -pos, side="right")
        # The retained prefix must exceed the largest budget. All positives
        # at or below its last score then contribute zero, even for split ties.
        pending = []
        step = max(1, 500_000 // max(length, pos.size))
        for start in range(0, len(waiting), step):
            rows = waiting[start : start + step]
            block = w[rows]
            prefix = np.zeros((len(rows), length + 1), dtype=np.int64)
            np.cumsum(block[:, i] * block[:, j], axis=1, out=prefix[:, 1:])
            ok = prefix[:, -1] > total[rows] // 1000
            pending.append(rows[~ok])
            good = rows[ok]
            m = prefix[ok][:, rank]
            count = total[good, None]
            positive_mass = np.tile(w[good], (1, slots))
            credit = -np.log10(np.clip(1000 * m / count, 0.1, 1))
            result["log_tar"][good] = (positive_mass * credit).sum(1) / pos.size
            for d in (1000, 10000):
                accepted = m <= count // d
                result[f"tar_{d}"][good] = (positive_mass * accepted).sum(1) / pos.size
        waiting = np.concatenate(pending)
        if length == total[0] and len(waiting):
            raise ArithmeticError("Incomplete negative mass for a full score panel")
        length = min(2 * length, total[0])
    return result
