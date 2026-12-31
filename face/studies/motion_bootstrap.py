"""Paired identity bootstrap for two disjoint template rosters."""

import numpy as np


def _pair(base, alt):
    base, alt = (np.asarray(score, dtype=np.float64) for score in (base, alt))
    if (
        base.ndim != 2
        or len(base) < 2
        or base.shape != (len(base), len(base))
        or alt.shape != base.shape
        or not np.isfinite(base).all()
        or not np.isfinite(alt).all()
    ):
        raise ValueError("Expected paired finite square scores for at least two identities")
    return base, alt


def _draw(rng, n):
    # A single distinct identity leaves FAR undefined. Redraw that split only.
    while True:
        w = np.bincount(rng.integers(n, size=n), minlength=n)
        impostors = n * n - int(w @ w)
        if impostors:
            return w, impostors


class _Impostors:
    """Cache the top 1% by score. Expand once if a draw needs a lower score."""

    def __init__(self, scores):
        self.cost = -scores
        np.fill_diagonal(self.cost, np.inf)
        n = len(scores)
        self.total = n * (n - 1)
        self._sort((self.total + 99) // 100)

    def _sort(self, count):
        flat = self.cost.ravel()
        if count == self.total:
            order = np.argsort(flat)[:count]
        else:
            subset = np.argpartition(flat, count - 1)[:count]
            order = subset[np.argsort(flat[subset])]
        self.tail = flat[order]
        self.i, self.j = np.divmod(order, len(self.cost))

    def boundary(self, w, allowed):
        """First excluded score, accounting for repeated and absent identities."""
        mass = np.cumsum(w[self.i] * w[self.j])
        if mass[-1] <= allowed:
            self._sort(self.total)
            mass = np.cumsum(w[self.i] * w[self.j])
        return -self.tail[np.searchsorted(mass, allowed, side="right")]

    def accepted(self, w, boundary):
        # The cached tail may end in a tie. Equality is safe under strict >.
        if len(self.tail) < self.total and -boundary > self.tail[-1]:
            self._sort(self.total)
        stop = np.searchsorted(self.tail, -boundary, side="left")
        return w[self.i[:stop]] @ w[self.j[:stop]]


def intervals(cal_base, cal_alt, test_base, test_alt, *, repeats=2000, seed=172, far=0.001):
    """Return pointwise 95% percentile intervals for alternate minus baseline.

    Score [i, j] compares template A of identity i with template B of identity
    j. Rows and columns must correspond across methods within each split.
    Calibration and test identities must be disjoint. Each method refits its
    cutoff on the same calibration draw and uses the same independent test draw.
    """
    if not isinstance(repeats, (int, np.integer)) or repeats < 1 or not 0 <= far < 1:
        raise ValueError("Expected positive integer repeats and 0 <= far < 1")
    cal = _pair(cal_base, cal_alt)
    test = _pair(test_base, test_alt)
    methods = [(_Impostors(c), _Impostors(t), t.diagonal()) for c, t in zip(cal, test, strict=True)]
    rng = np.random.default_rng(seed)
    rates = np.empty((repeats, 2, 2))
    for draw in range(repeats):
        wc, nc = _draw(rng, len(cal[0]))
        wt, nt = _draw(rng, len(test[0]))
        allowed = int(far * nc)
        for j, (calibration, impostors, genuine) in enumerate(methods):
            boundary = calibration.boundary(wc, allowed)
            rates[draw, j, 0] = wt[genuine > boundary].sum() / len(wt)
            rates[draw, j, 1] = impostors.accepted(wt, boundary) / nt
    low, high = np.quantile(rates[:, 1] - rates[:, 0], [0.025, 0.975], axis=0)
    return {
        "tar_low": float(low[0]),
        "tar_high": float(high[0]),
        "far_low": float(low[1]),
        "far_high": float(high[1]),
    }
