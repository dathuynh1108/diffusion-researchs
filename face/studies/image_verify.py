"""All unordered image pairs, recalibrated on paired owner bootstrap draws.

Validation and test use independent identities. Reuse the seed and owner order
across model arms. Draw zero contains each owner exactly once. Remaining draws
are conditional on the fitted embeddings and share each owner's ten images.
"""

import numpy as np

from .paired_test import _sample

_DENOMS = (1000, 10000)
_BLOCK = 32


def _panel(z):
    x = np.asarray(z, dtype=np.float64)
    if x.ndim != 3 or x.shape[0] < 2 or x.shape[1] != 10 or not x.shape[2]:
        raise ValueError("Expected [owner,10,dimension] with at least two owners")
    norms = np.linalg.norm(x, axis=2, keepdims=True)
    if not np.allclose(norms, 1, atol=1e-6):
        raise ValueError("Expected finite unit embeddings")
    return x / norms


def _draws(n, m, reps, seed):
    """Follow paired_test draw order, redrawing degenerate pairs on tiny panels."""
    rng = np.random.default_rng(seed)
    sizes = (np.full(n, 10), np.full(m, 10))
    val = np.empty((reps + 1, n), dtype=np.int64)
    test = np.empty((reps + 1, m), dtype=np.int64)
    for r in range(reps + 1):
        while True:
            v, t = (_sample(s, rng if r else None) for s in sizes)
            if v[2] and t[2]:
                val[r], test[r] = v[0], t[0]
                break
    return val, test


def _blocks(z):
    """Each block holds rows of owners and columns from the first row onward."""
    a, b = np.triu_indices(10, k=1)
    for start in range(0, len(z), _BLOCK):
        rows = z[start : start + _BLOCK]
        scores = rows.reshape(-1, z.shape[-1]) @ z[start:].reshape(-1, z.shape[-1]).T
        np.clip(scores, -1, 1, out=scores)
        offsets = 10 * np.arange(len(rows))[:, None]
        positive = scores[offsets + a, offsets + b]
        for i in range(len(rows)):
            scores[i * 10 : (i + 1) * 10, : (i + 1) * 10] = -np.inf
        yield start, scores, positive


def _tail(z, length):
    """Keep the globally highest negative scores and both endpoint owners."""
    positive = np.empty((len(z), 45))
    tail = np.empty(0)
    left = right = np.empty(0, dtype=np.int64)
    for start, block, pos in _blocks(z):
        positive[start : start + len(pos)] = pos
        flat = block.ravel()
        # Once full, drop cells at or below the retained boundary. The final
        # weighted mass check ensures a split boundary tie cannot affect TAR.
        floor = tail.min() if len(tail) == length else -np.inf
        indices = np.flatnonzero(flat > floor)
        if len(indices) > length:
            indices = indices[np.argpartition(flat[indices], -length)[-length:]]
        i, j = np.divmod(indices, block.shape[1])
        tail = np.concatenate((tail, flat[indices]))
        left = np.concatenate((left, start + i // 10))
        right = np.concatenate((right, start + j // 10))
        if len(tail) > length:
            keep = np.argpartition(tail, -length)[-length:]
            tail, left, right = tail[keep], left[keep], right[keep]
    order = np.argsort(-tail)
    return positive.ravel(), tail[order], left[order], right[order]


def _shifted_fa(z, w, cuts):
    """Exact fallback when a transferred cutoff lies below the retained tail."""
    common = np.zeros((len(z), len(z)))
    counts = np.zeros(len(w), dtype=np.int64)
    low, high = cuts.min(), cuts.max()
    for start, block, pos in _blocks(z):
        # Scores above every cutoff can be collapsed to counts per owner pair.
        common[start : start + len(pos), start:] = (
            (block > high).reshape(len(pos), 10, -1, 10).sum((1, 3))
        )
        i, j = np.nonzero((block > low) & (block <= high))
        if not len(i):
            continue
        values = -block[i, j]
        order = np.argsort(values)
        stops = np.searchsorted(values[order], -cuts, side="left")
        left, right = start + i[order] // 10, start + j[order] // 10
        for r, stop in enumerate(stops):
            counts[r] += w[r, left[:stop]] @ w[r, right[:stop]]
    return counts + ((w @ common) * w).sum(1)


def _measure(z, w, calibrated=None):
    """Estimate tail quantiles or apply validation cuts and integrate test ROC."""
    # Each unordered pair of distinct owners contributes 100 image pairs.
    total = 50 * (len(z) ** 2 - (w * w).sum(1))
    budgets = total[:, None] // _DENOMS
    length = min(total[0], 2 * budgets[0, 0] + 128)
    cuts = np.empty_like(budgets, dtype=float)
    tar = np.empty_like(cuts)
    far = np.full_like(cuts, np.nan)
    roc = np.empty_like(cuts)
    area = np.empty(len(w))
    waiting = np.arange(len(w))
    while len(waiting):
        positive, tail, left, right = _tail(z, length)
        prefix = np.zeros(length + 1, dtype=np.int64)
        if calibrated is not None:
            # Include negative ties with each genuine y when computing its rank.
            ranks = np.searchsorted(-tail, -positive, side="right")
            accepted = np.searchsorted(-tail, -calibrated, side="left")
        pending = []
        for r in waiting:
            np.cumsum(w[r, left] * w[r, right], out=prefix[1:])
            if prefix[-1] <= budgets[r, 0]:
                pending.append(r)
                continue
            if calibrated is None:
                excluded = np.searchsorted(prefix[1:], budgets[r], side="right")
                cuts[r] = tail[excluded]
                continue
            mass = np.repeat(w[r], 45)
            above = prefix[ranks]
            # y passes at budget floor(u*N) iff #neg >= y is at most floor(u*N).
            # Integrate this step over log10(u) in [-4,-3] without a grid.
            credit = -np.log10(np.clip(1000 * above / total[r], 0.1, 1))
            area[r] = (mass * credit).sum() / len(positive)
            for k in range(2):
                roc[r, k] = mass @ (above <= budgets[r, k]) / len(positive)
                tar[r, k] = mass @ (positive > calibrated[r, k]) / len(positive)
                if calibrated[r, k] >= tail[-1] or length == total[0]:
                    far[r, k] = prefix[accepted[r, k]] / total[r]
        if pending and length == total[0]:
            raise ArithmeticError("Insufficient weighted mass in complete negative set")
        waiting = pending
        length = min(total[0], 2 * length)
    if calibrated is None:
        return cuts
    results = {"log_tar": area}
    for k, d in enumerate(_DENOMS):
        missing = np.isnan(far[:, k])
        if missing.any():
            counts = _shifted_fa(z, w[missing], calibrated[missing, k])
            far[missing, k] = counts / total[missing]
        results[f"threshold_{d}"] = calibrated[:, k]
        results[f"tar_{d}"] = tar[:, k]
        results[f"far_{d}"] = far[:, k]
        results[f"roc_{d}"] = roc[:, k]
    return results


def summarize(val, test, *, reps=1000, seed=7811):
    """Return point-first arrays of fractional rates and validation thresholds.

    Inputs are disjoint [owner,10,dimension] panels. A score must strictly
    exceed the first excluded validation negative for tar and far. roc and
    log_tar use test-only negative ranks and do not select deployed cutoffs.
    """
    val, test = _panel(val), _panel(test)
    if val.shape[2] != test.shape[2]:
        raise ValueError("Expected the same embedding dimension on both splits")
    if not isinstance(reps, (int, np.integer)) or reps < 0:
        raise ValueError("Expected a nonnegative integer number of bootstrap draws")
    v, t = _draws(len(val), len(test), reps, seed)
    return _measure(test, t, _measure(val, v))
