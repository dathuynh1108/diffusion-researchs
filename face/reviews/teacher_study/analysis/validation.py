"""Repeated, owner-disjoint evaluation of deterministic verification scores.

The callback must fit only on its first Panel and be deterministic for a given
fit set. No fitting, normalization or parameter selection on target identities.
Its arrays must align [enrollment slot, probe slot, probe owner, enrolled owner].
Swapping halves reuses the same fitted scores. Intervals reweight owners across
all appearances and recalibrate each time, conditional on the fitted models and
the splits. Counts pool test appearances, not independent transactions.
"""

from collections import defaultdict
from dataclasses import dataclass

import numpy as np

from .intervals import neg_tail, weights


def splits(repeats, seed):
    """Each owner is tested 3 or 4 times in the ten folds of a repeat."""
    rng = np.random.default_rng(seed)
    for rep in range(repeats):
        order = rng.permutation(474)
        for i in range(5):
            rotated = np.roll(order, -100 * i)
            a, b = np.split(rng.permutation(rotated[100:]), 2)
            yield rep, 2 * i, rotated[:100], a, b


@dataclass
class _Side:
    z: np.ndarray
    w: np.ndarray
    tail: np.ndarray
    cumulative: np.ndarray
    limits: dict
    totals: np.ndarray


def _calibrate(z, w, denoms):
    """Weighted rank cutoff on unordered draws of owners, using directed pairs."""
    n = w.shape[1]
    z = np.asarray(z, dtype=float)
    if z.shape != (4, 4, n, n) or not np.isfinite(z).all():
        raise ValueError("Expected finite scores of shape (4,4,n,n)")
    size = w.sum(1)
    neg = 16 * (size**2 - (w * w).sum(1))
    if (neg <= 0).any():
        raise ValueError("Every draw needs at least two distinct owners")
    budget = neg // min(denoms)
    tail, i, j, _ = neg_tail(z)
    length = min(len(tail), int(2 * budget.max() + 64))
    while True:
        mass = (w[:, i[:length]] * w[:, j[:length]]).cumsum(axis=1)
        if np.all(mass[:, -1] > budget) or length >= len(tail):
            break
        length = min(2 * length, len(tail))
    limits = {}
    for d in denoms:
        rank = (mass <= (neg // d)[:, None]).sum(1)
        limits[d] = tail[np.minimum(rank, length - 1)]
        # Concentrated errors may disappear when their owners are absent.
        # For those draws use the exact expanded off-diagonal distribution.
        for r in np.flatnonzero(rank == length):
            owners = np.arange(n).repeat(w[r])
            left, right = np.nonzero(owners[:, None] != owners[None, :])
            values = z[..., owners[left], owners[right]].ravel()
            k = len(values) // d
            limits[d][r] = np.partition(values, -k - 1)[-k - 1]
    return _Side(z, w, tail[:length], mass, limits, np.column_stack((16 * size, neg)))


def _counts(side, limit):
    """Strict comparisons at each draw's own or transferred threshold."""
    z, w = side.z, side.w
    pos = z.diagonal(axis1=-2, axis2=-1).reshape(16, -1)
    unique, lookup = np.unique(limit, return_inverse=True)
    hits = (pos[None] > unique[:, None, None]).sum(1)
    tp = (w * hits[lookup]).sum(1)
    rank = np.searchsorted(-side.tail, -limit)
    fa = side.cumulative[np.arange(len(rank)), rank - 1].copy()
    fa[rank == 0] = 0
    # A transferred cutoff may fall below the retained tail under severe shift.
    outside = rank == len(side.tail)
    for t in np.unique(limit[outside]):
        mask = limit == t
        over = (z > t).sum(axis=(0, 1))
        np.fill_diagonal(over, 0)
        fa[mask] = ((w[mask] @ over) * w[mask]).sum(1)
    return np.column_stack((tp, fa))


def _point(accepted, reference):
    fixed = accepted & ~reference
    lost = reference & ~accepted
    added = int(fixed.diagonal(axis1=-2, axis2=-1).sum())
    gone = int(lost.diagonal(axis1=-2, axis2=-1).sum())
    return {
        "fixed": added,
        "lost": gone,
        "fa_new": int(fixed.sum()) - added,
        "fa_gone": int(lost.sum()) - gone,
    }


def _stats(counts, totals, baseline):
    tp, fa = map(int, counts[0])
    g, i = map(int, totals[0])
    return {
        "genuine": g,
        "impostors": i,
        "tp": tp,
        "fa": fa,
        "tar": tp / g,
        "far": fa / i,
        "tar_pp": (tp - int(baseline[0, 0])) * 100 / g,
        "far_ppm": (fa - int(baseline[0, 1])) * 1e6 / i,
    }


def _evaluate(all_data, score, base, scheme, w, denoms, encoder):
    rows = []
    totals = np.zeros((len(w), 2), dtype=np.int64)
    pooled = defaultdict(lambda: np.zeros_like(totals))
    methods = None
    for rep, fold, fit, a, b in scheme:
        first = score(all_data[fit], all_data[a])
        second = score(all_data[fit], all_data[b])
        if methods is None:
            methods = [base, *(k for k in first if k != base)]
        if set(methods) != set(first) or first.keys() != second.keys():
            raise ValueError("Expected consistent method names including the baseline")
        refs = {}
        for method in methods:
            sides = [
                _calibrate(z, w[:, ids], denoms)
                for z, ids in [(first[method], a), (second[method], b)]
            ]
            for offset, test in enumerate(sides):
                true = test.z.diagonal(axis1=-2, axis2=-1)
                rival = np.where(
                    np.eye(test.z.shape[-1], dtype=bool), -np.inf, test.z
                ).max(-1)
                margin = float((true - rival).mean())
                if method == base:
                    totals += test.totals
                for rule, source in (("transfer", sides[1 - offset]), ("roc", test)):
                    for d in denoms:
                        key = offset, rule, d
                        limit = source.limits[d]
                        counts = _counts(test, limit)
                        accepted = test.z > limit[0]
                        if method == base:
                            refs[key] = accepted, counts, margin
                        ref, original, base_margin = refs[key]
                        rows.append(
                            dict(
                                encoder=encoder,
                                repeat=rep,
                                fold=fold + offset,
                                method=method,
                                base=base,
                                rule=rule,
                                denom=d,
                                threshold=float(limit[0]),
                                **_point(accepted, ref),
                                avg_true=float(true.mean()),
                                margin=margin,
                                delta_margin=margin - base_margin,
                                **_stats(counts, test.totals, original),
                            )
                        )
                        pooled[method, rule, d] += counts
    return rows, pooled, totals


def _summary(rows, pooled, totals, encoder, base, repeats, seed):
    for (method, rule, d), counts in pooled.items():
        group = [
            r for r in rows if (r["method"], r["rule"], r["denom"]) == (method, rule, d)
        ]
        original = pooled[base, rule, d]
        delta = (counts[1:] - original[1:]) / totals[1:] * [100, 1e6]
        lo, hi = np.quantile(delta, [0.025, 0.975], axis=0)
        diff = np.array([r["fixed"] - r["lost"] for r in group])
        yield dict(
            encoder=encoder,
            method=method,
            base=base,
            rule=rule,
            denom=d,
            owners=474,
            folds=len(group),
            repeats=repeats,
            seed=seed,
            draws=len(delta),
            **{
                k: sum(r[k] for r in group)
                for k in ("fixed", "lost", "fa_new", "fa_gone")
            },
            **{
                k: float(np.mean([r[k] for r in group]))
                for k in ("avg_true", "margin", "delta_margin")
            },
            wins=int((diff > 0).sum()),
            ties=int((diff == 0).sum()),
            losses=int((diff < 0).sum()),
            **_stats(counts, totals, original),
            tar_pp_lo=lo[0],
            tar_pp_hi=hi[0],
            far_ppm_lo=lo[1],
            far_ppm_hi=hi[1],
        )


def run(
    panel,
    score,
    base="baseline",
    repeats=1,
    draws=1000,
    seed=17306,
    denoms=(10000, 1000),
):
    """Return aggregate per-fold rates and paired, pointwise owner-bootstrap CIs."""
    if (
        not panel
        or repeats < 1
        or draws < 1
        or not denoms
        or len(set(denoms)) != len(denoms)
        or min(denoms) < 1000
    ):
        raise ValueError(
            "Need data, positive repeats and draws, distinct denominators >=1000"
        )
    scheme = list(splits(repeats, seed))
    w = weights(474, draws, np.random.default_rng(seed + 1))
    folds, summary = [], []
    for name, data in panel.items():
        if data.z.shape[:2] != (474, 14) or data.yaw.shape != (474, 14):
            raise ValueError("Expected 474 owners and 14 views")
        rows, counts, totals = _evaluate(data, score, base, scheme, w, denoms, name)
        folds.extend(rows)
        summary.extend(_summary(rows, counts, totals, name, base, repeats, seed))
    return {"folds": folds, "summary": summary}
