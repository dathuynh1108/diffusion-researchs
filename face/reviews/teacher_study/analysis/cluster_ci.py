"""Paired owner-bootstrap intervals conditional on fitted scores and gallery.

Positive pairs carry w_i. Directed negative pairs carry w_i*w_j for distinct
original owners, even if an owner was sampled more than once. The same weights
are used for both methods, roles and all slots. No thresholds are refitted in
the fixed comparison. The diagnostic ROC recomputes the first excluded negative
for each method on every draw. Ties at that cutoff are always rejected.
"""

import numpy as np

from .intervals import weights


def _owner_weights(n, reps, seed):
    rng = np.random.default_rng(seed)
    w = weights(n, reps, rng)
    # Small toy panels can give draws with no distinct-owner comparisons.
    redrawn = 0
    invalid = w.max(1) == n
    while invalid.any():
        size = int(invalid.sum())
        redrawn += size
        w[invalid] = weights(n, size, rng)[1:]
        invalid = w.max(1) == n
    return w, redrawn


def _tail(z, length):
    """Highest off-diagonal cells, retaining slot and owner coordinates."""
    slots, n, _ = z.shape
    flat = z.ravel()
    count = length + slots * n  # allow all diagonal entries to precede this tail
    idx = np.argpartition(flat, -count)[-count:]
    idx = idx[((idx // n) % n) != idx % n]
    idx = idx[np.argsort(flat[idx])[::-1][:length]]
    return flat[idx], np.unravel_index(idx, z.shape)


def _roc(z, w, budget, covered):
    """Grow the negative tail only for draws missing enough of its mass."""
    slots, n, _ = z.shape
    total = slots * n * (n - 1)
    length = min(total, 2 * int(budget.max()) + 64)
    waiting = np.arange(len(w))
    cuts = np.empty(len(w))
    fa = np.zeros(len(w), dtype=np.int64)
    one = np.zeros_like(fa)
    while len(waiting):
        scores, (d, i, j) = _tail(z, length)
        if covered is not None:
            mixed = covered[d, i] != covered[d, j]
        pending = []
        step = max(1, 500_000 // length)
        for start in range(0, len(waiting), step):
            rows = waiting[start : start + step]
            block = w[rows]
            mass = block[:, i] * block[:, j]
            cumulative = mass.cumsum(1)
            rank = (cumulative <= budget[rows, None]).sum(1)
            ok = rank < length
            pending.append(rows[~ok])
            good = rows[ok]
            cuts[good] = scores[rank[ok]]
            # Rewind to the start of a tie, including when it spans the tail.
            above = np.searchsorted(-scores, -cuts[good])
            fa[good] = np.where(above, cumulative[ok, above - 1], 0)
            if covered is not None:
                crossed = (mass * mixed).cumsum(1)
                one[good] = np.where(above, crossed[ok, above - 1], 0)
        waiting = np.concatenate(pending)
        if length == total and len(waiting):
            raise ArithmeticError("Unreachable rank in full negative distribution")
        length = min(2 * length, total)
    return cuts, fa, one


def _fixed(z, w, t, covered):
    """Exact weighted counts even when a fixed cutoff is below the ROC tail."""
    accepted = z > t
    diag = np.arange(z.shape[-1])
    accepted[:, diag, diag] = False
    # BLAS evaluates exact integer-valued counts for these panel sizes.
    wf = w.astype(float)

    def count(mask):
        pairs = mask.sum(0, dtype=float)
        return ((wf @ pairs) * wf).sum(1).astype(np.int64)

    fa = count(accepted)
    if covered is None:
        return fa, None
    mixed = covered[:, :, None] != covered[:, None, :]
    return fa, count(accepted & mixed)


def _counts(z, w, threshold, budget, covered):
    pos = z.diagonal(axis1=-2, axis2=-1)
    fixed_tp = w @ (pos > threshold).sum(0)
    fixed_fa, fixed_one = _fixed(z, w, threshold, covered)
    cuts, fa, one = _roc(z, w, budget, covered)
    tp = np.zeros(len(w), dtype=np.int64)
    for slot in pos:
        tp += ((slot > cuts[:, None]) * w).sum(1)
    return {"fixed": (fixed_tp, fixed_fa, fixed_one), "roc": (tp, fa, one)}, float(
        cuts[0]
    )


def _interval(out, key, difference, total, scale):
    valid = total > 0
    draws = valid.copy()
    draws[0] = False
    delta = difference[draws] * scale / total[draws]
    out[key] = float(difference[0] * scale / total[0]) if valid[0] else None
    lo, hi = np.quantile(delta, [0.025, 0.975]) if delta.size else (None, None)
    out[key + "_lo"] = float(lo) if lo is not None else None
    out[key + "_hi"] = float(hi) if hi is not None else None


def compare(a, b, ta, tb, denom, *, reps=1000, seed=17309, covered=None):
    """A minus B, point estimates and paired 95% percentile intervals.

    Scores are aligned [n,n] or [slot,n,n], with larger values more similar.
    tar_pp is in percentage points, far_ppm is per million negative pairs.
    Optional bool covered[n] or covered[slot,n] selects the actual gallery
    membership of each owner. fmr1_ppm uses only mixed-membership negatives.
    Draws with no such negatives contribute only to the unconditional rates.
    """
    a, b = np.asarray(a, dtype=float), np.asarray(b, dtype=float)
    if (
        a.shape != b.shape
        or a.ndim not in (2, 3)
        or a.shape[-1] != a.shape[-2]
        or a.shape[-1] < 2
        or not a.size
    ):
        raise ValueError(
            "Expected aligned square score matrices with at least two owners"
        )
    if (
        not np.isfinite(a).all()
        or not np.isfinite(b).all()
        or not np.isfinite([ta, tb]).all()
    ):
        raise ValueError("Scores and thresholds must be finite")
    if (
        not isinstance(denom, (int, np.integer))
        or denom < 2
        or not isinstance(reps, (int, np.integer))
        or reps < 1
    ):
        raise ValueError("Expected integer denom >= 2 and reps >= 1")
    n = a.shape[-1]
    a, b = a.reshape(-1, n, n), b.reshape(-1, n, n)
    slots = len(a)
    w, redrawn = _owner_weights(n, reps, seed)
    pos = np.full(len(w), slots * n, dtype=np.int64)
    neg = slots * (n * n - (w * w).sum(1))
    budget = neg // denom
    out = {
        "owners": n,
        "slots": slots,
        "reps": int(reps),
        "seed": int(seed),
        "redrawn": redrawn,
        "denom": int(denom),
        "budget": int(budget[0]),
        "genuine": int(pos[0]),
        "impostors": int(neg[0]),
    }
    if covered is not None:
        covered = np.asarray(covered)
        if covered.dtype != bool or covered.shape not in ((n,), (slots, n)):
            raise ValueError("Expected boolean coverage of shape [n] or [slots,n]")
        covered = np.broadcast_to(covered, (slots, n))
        inside = w @ covered.T
        one = 2 * (inside * (n - inside)).sum(1)
        out["impostors1"] = int(one[0])
        out["fa1_reps"] = int((one[1:] > 0).sum())
    left, out["roc_cut_a"] = _counts(a, w, ta, budget, covered)
    right, out["roc_cut_b"] = _counts(b, w, tb, budget, covered)
    for rule in ("fixed", "roc"):
        for label, counts in (("a", left[rule]), ("b", right[rule])):
            out[f"{rule}_tp_{label}"] = int(counts[0][0])
            out[f"{rule}_fa_{label}"] = int(counts[1][0])
            if covered is not None:
                out[f"{rule}_fa1_{label}"] = int(counts[2][0])
        x, y = left[rule], right[rule]
        _interval(out, rule + "_tar_pp", x[0] - y[0], pos, 100.0)
        _interval(out, rule + "_far_ppm", x[1] - y[1], neg, 1e6)
        if covered is not None:
            _interval(out, rule + "_fmr1_ppm", x[2] - y[2], one, 1e6)
    return out
