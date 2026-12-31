"""Diagnostic paired FMR comparison using test genuine scores to match TAR.

The target is the number accepted by a fixed reference rule in each draw.
Both candidates are rethresholded using the highest inclusive genuine cutoff
meeting that target. Boundary ties are kept, with no interpolation. This is
an empirical comparison of rankings, not a threshold transferable to users.
"""

import numpy as np

from .cluster_ci import _interval, _owner_weights


def _match(z, w, target):
    """Weighted order statistic and actual number of accepted genuine trials."""
    n = z.shape[-1]
    genuine = z.diagonal(axis1=-2, axis2=-1).ravel()
    order = np.argsort(genuine)
    owners = order % n
    values = np.r_[genuine[order], np.inf]  # target zero means reject all
    cuts = np.empty(len(target))
    tp = np.empty_like(target)
    # Chunk rows to bound memory independently of the number of bootstrap draws.
    step = max(1, 500_000 // len(order))
    for start in range(0, len(w), step):
        rows = slice(start, start + step)
        mass = w[rows, owners].cumsum(1)
        missed = len(genuine) - target[rows]
        rank = (mass <= missed[:, None]).sum(1)
        cuts[rows] = values[rank]
        lower = np.searchsorted(values, cuts[rows], side="left")
        below = mass[np.arange(len(rank)), lower - 1]
        tp[rows] = len(genuine) - np.where(lower, below, 0)
    return cuts, tp


def _false_accepts(z, w, cuts, covered):
    """Count negatives by visiting each eligible cell once, in cutoff bins."""
    n = z.shape[-1]
    unique, group = np.unique(cuts, return_inverse=True)
    eligible = z >= unique[0]
    diag = np.arange(n)
    eligible[:, diag, diag] = False
    locations = np.flatnonzero(eligible)
    # A cell enters the accepted set at the largest cutoff no greater than its score.
    bins = np.searchsorted(unique, z.ravel()[locations], side="right") - 1
    ends = np.bincount(bins, minlength=len(unique)).cumsum()
    locations = locations[np.argsort(bins, kind="stable")]
    if covered is not None:
        slot, i, j = np.unravel_index(locations, z.shape)
        mixed = covered[slot, i] != covered[slot, j]
    pairs = locations % (n * n)
    accepted = np.zeros(n * n)
    one = np.zeros(n * n) if covered is not None else None
    fa = np.zeros(len(w), dtype=np.int64)
    fa1 = np.zeros_like(fa)
    for k in reversed(range(len(unique))):
        block = slice(ends[k - 1] if k else 0, ends[k])
        add = pairs[block]
        np.add.at(accepted, add, 1)
        rows = group == k
        wf = w[rows].astype(float)
        fa[rows] = ((wf @ accepted.reshape(n, n)) * wf).sum(1)
        if covered is not None:
            np.add.at(one, add[mixed[block]], 1)
            fa1[rows] = ((wf @ one.reshape(n, n)) * wf).sum(1)
    return fa, fa1


def compare(a, b, base, t, *, reps=1000, seed=17309, covered=None):
    """Return A minus B, FMR in ppm with paired 95% percentile intervals.

    Inputs share shape [slot,n,n] with aligned positive diagonals. Reference
    decisions use base > t. Candidate decisions use score >= cut. For an empty
    target, the cutoff is +infinity. Optional covered[n] or covered[slot,n]
    gives actual gallery membership. FMR1 conditions on exactly one member.
    Scores, gallery, and t are fixed. All slots and roles share owner weights.
    """
    a, b, base = (np.asarray(x, dtype=float) for x in (a, b, base))
    if not (
        a.shape == b.shape == base.shape
        and a.ndim == 3
        and a.shape[1] == a.shape[2]
        and a.shape[1] >= 2
        and len(a)
    ):
        raise ValueError("Expected aligned [slot,n,n] arrays and at least two owners")
    if (
        np.ndim(t)
        or not np.isfinite(t)
        or not all(np.isfinite(x).all() for x in (a, b, base))
    ):
        raise ValueError("Expected finite scores and a finite reference cutoff")
    if not isinstance(reps, (int, np.integer)) or reps < 1:
        raise ValueError("Expected positive integer reps")
    slots, n, _ = base.shape
    w, redrawn = _owner_weights(n, reps, seed)
    target = w @ (base.diagonal(axis1=-2, axis2=-1) > t).sum(0)
    negatives = slots * (n * n - (w * w).sum(1))
    result = {
        "owners": n,
        "slots": slots,
        "genuine": slots * n,
        "impostors": int(negatives[0]),
        "seed": int(seed),
        "reps": int(reps),
        "redrawn": redrawn,
        "target_tp": int(target[0]),
        "base_cut": float(t),
        "inclusive": True,
        "interpolated": False,
    }
    if covered is not None:
        covered = np.asarray(covered)
        if covered.dtype != bool or covered.shape not in ((n,), (slots, n)):
            raise ValueError("Expected boolean coverage of shape [n] or [slots,n]")
        covered = np.broadcast_to(covered, (slots, n))
        inside = w @ covered.T
        mixed = 2 * (inside * (n - inside)).sum(1)
        result["impostors1"] = int(mixed[0])
        result["fa1_reps"] = int((mixed[1:] > 0).sum())
    counts = {}
    for key, z in (("a", a), ("b", b)):
        cuts, tp = _match(z, w, target)
        fa, fa1 = _false_accepts(z, w, cuts, covered)
        counts[key] = (fa, fa1)
        result["cut_" + key] = float(cuts[0])
        result["tp_" + key] = int(tp[0])
        result["fa_" + key] = int(fa[0])
        result["excess_tp_" + key] = int(tp[0] - target[0])
        result["tied_draws_" + key] = int((tp[1:] > target[1:]).sum())
        result["max_excess_" + key] = int((tp[1:] - target[1:]).max())
        if covered is not None:
            result["fa1_" + key] = int(fa1[0])
    _interval(result, "far_ppm", counts["a"][0] - counts["b"][0], negatives, 1e6)
    if covered is not None:
        _interval(result, "fmr1_ppm", counts["a"][1] - counts["b"][1], mixed, 1e6)
    return result
