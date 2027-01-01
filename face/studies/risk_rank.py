"""Paired, owner-weighted AUROCs for predicting future verification failures."""

import numpy as np

_BLOCK_CELLS = 250_000


def _ranks(column, positive, negative):
    """Endpoints of the entire tied group in ascending negative scores."""
    order = np.argsort(column[negative], kind="stable")
    values = column[negative[order]]
    query = column[positive]
    return (
        order,
        values.searchsorted(query, "left"),
        values.searchsorted(query, "right"),
    )


def auc_draws(scores, y, weights):
    """Return float64 [draw, method] AUROC, with the observed sample in row zero.

    Scores [owner, method] increase with rejection risk. Label 1 means the
    future genuine pair was rejected. The caller supplies shared nonnegative
    weights [draw, owner] and must keep both classes in every paired draw.
    Each positive-negative pair receives product weight and half credit on ties.
    """
    scores, y, weights = map(np.asarray, (scores, y, weights))
    if scores.ndim != 2 or not scores.size or y.shape != (scores.shape[0],):
        raise ValueError("Expected scores [owners, methods] and labels [owners]")
    if weights.ndim != 2 or not len(weights) or weights.shape[1] != len(y):
        raise ValueError(
            "Expected weights [draws, owners] including the point estimate"
        )
    if any(x.dtype.kind not in "biuf" for x in (scores, y, weights)):
        raise ValueError("Expected real numeric arrays")
    if not np.isfinite(scores).all() or not ((y == 0) | (y == 1)).all():
        raise ValueError("Expected finite scores and binary labels")
    if not (weights[0] == 1).all():
        raise ValueError("Draw 0 must use unit owner weights")
    positive, negative = np.flatnonzero(y == 1), np.flatnonzero(y == 0)
    if not len(positive) or not len(negative):
        raise ValueError("AUROC requires both classes")

    ranks = [_ranks(column, positive, negative) for column in scores.T]
    result = np.empty((len(weights), scores.shape[1]), dtype=np.float64)
    step = max(1, _BLOCK_CELLS // len(y))
    for start in range(0, len(weights), step):
        rows = slice(start, start + step)
        block = weights[rows]
        if not np.isfinite(block).all() or (block < 0).any():
            raise ValueError("Owner weights must be finite and nonnegative")
        pos, neg = block[:, positive], block[:, negative]
        maxima = np.stack((pos.max(1), neg.max(1)))
        missing = np.flatnonzero((maxima == 0).any(0))
        if missing.size:
            raise ValueError(
                f"Draw {start + missing[0]} requires positive mass in both classes"
            )
        # Binary rescaling per class cancels in the ratio. It prevents overflow
        # and preserves exact half-credit counts for ordinary bootstrap weights.
        powers = np.frexp(maxima)[1]
        pos = np.ldexp(pos.astype(np.float64, copy=False), -powers[0, :, None])
        neg = np.ldexp(neg.astype(np.float64, copy=False), -powers[1, :, None])
        total = 2 * pos.sum(1) * neg.sum(1)
        prefix = np.zeros((len(block), len(negative) + 1), dtype=np.float64)
        for j, (order, lower, upper) in enumerate(ranks):
            np.cumsum(neg[:, order], axis=1, out=prefix[:, 1:])
            # Twice the mass strictly below each positive plus its tied mass.
            credit = prefix[:, lower] + prefix[:, upper]
            result[rows, j] = (pos * credit).sum(1) / total
    # Fractional weights can leave a perfect ranking just above one by roundoff.
    return np.clip(result, 0.0, 1.0, out=result)
