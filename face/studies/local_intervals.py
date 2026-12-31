"""Paired identity intervals for matched test ROC and calibrated verification."""

import numpy as np

from .motion_bootstrap import _draw, _pair

_BLOCK = 128


class _Tail:
    """Index high impostor scores in row blocks without copying the full matrix."""

    def __init__(self, scores, far):
        self.scores = scores
        self.total = len(scores) * (len(scores) - 1)
        self._cache(max(64, 4 * int(self.total * far) + 4))

    def _cache(self, count):
        count = min(count, self.total)
        scores = self.scores
        n = len(scores)
        top = np.empty(0, dtype=np.intp)
        for start in range(0, n, _BLOCK):
            block = scores[start : start + _BLOCK]
            # At most one diagonal entry per row can occupy a selected slot.
            take = min(count + len(block), block.size)
            indices = np.argpartition(block, -take, axis=None)[-take:] + start * n
            top = np.concatenate((top, indices[indices // n != indices % n]))
            if len(top) > count:
                top = top[np.argpartition(scores.flat[top], -count)[-count:]]
        order = top[np.argsort(-scores.flat[top])]
        self.cost = -scores.flat[order]
        self.i, self.j = np.divmod(order, n)

    def boundary(self, w, allowed):
        """Return the first excluded score, even if high-ranked IDs were omitted."""
        while True:
            mass = np.cumsum(w[self.i] * w[self.j])
            if mass[-1] > allowed:
                return -self.cost[np.searchsorted(mass, allowed, side="right")]
            self._cache(2 * len(self.cost))

    def accepted(self, w, threshold):
        if len(self.cost) < self.total and threshold < -self.cost[-1]:
            # A large calibration shift can put many test scores above the
            # cutoff. Count these directly without sorting a dense test set.
            count = 0
            for start in range(0, len(w), _BLOCK):
                block = self.scores[start : start + _BLOCK] > threshold
                count += np.einsum("i,ij,j->", w[start : start + _BLOCK], block, w)
            diagonal = w[self.scores.diagonal() > threshold]
            return count - diagonal @ diagonal
        stop = np.searchsorted(self.cost, -threshold, side="left")
        return w[self.i[:stop]] @ w[self.j[:stop]]


def compare(cal_base, cal_alt, test_base, test_alt, *, far=1e-4, repeats=2000, seed=317):
    """Return paired 95% percentile limits as fractions, alternate minus base.

    Within each split, row i and column i represent the same identity in both
    methods. Calibration and test must be disjoint. ROC refits both cutoffs on
    the test draw. TAR and FAR transfer cutoffs from the calibration draw.
    All three measures reject scores tied at the first excluded impostor.
    """
    if not isinstance(repeats, (int, np.integer)) or repeats < 1 or not 0 <= far < 1:
        raise ValueError("Expected positive integer repeats and 0 <= far < 1")
    cal = _pair(cal_base, cal_alt)
    test = _pair(test_base, test_alt)
    methods = [(_Tail(c, far), _Tail(t, far), t.diagonal()) for c, t in zip(cal, test, strict=True)]
    rng = np.random.default_rng(seed)
    rates = np.empty((repeats, 2, 3))
    for draw in range(repeats):
        wc, nc = _draw(rng, len(cal[0]))
        wt, nt = _draw(rng, len(test[0]))
        for j, (calibration, impostors, genuine) in enumerate(methods):
            fixed = calibration.boundary(wc, int(far * nc))
            matched = impostors.boundary(wt, int(far * nt))
            rates[draw, j] = (
                wt[genuine > matched].sum() / len(wt),
                wt[genuine > fixed].sum() / len(wt),
                impostors.accepted(wt, fixed) / nt,
            )
    limits = np.quantile(rates[:, 1] - rates[:, 0], [0.025, 0.975], axis=0)
    return {
        f"{metric}_{bound}": float(limits[i, j])
        for i, bound in enumerate(("low", "high"))
        for j, metric in enumerate(("roc", "tar", "far"))
    }
