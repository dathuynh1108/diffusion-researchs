"""Streaming, paired verification bootstrap with several probes per identity."""

import numpy as np

from .local_intervals import _Tail
from .motion_bootstrap import _draw


class Tail:
    """Retain genuine scores and a sorted prefix of pooled impostor scores.

    Add one square probe-by-template matrix per view, with the same identity
    order on both axes and across all views. Higher scores mean closer matches.
    The input matrices may be discarded or overwritten immediately after add.
    """

    def __init__(self, n, probes=8, far=1e-4):
        if (
            not isinstance(n, (int, np.integer))
            or n < 2
            or not isinstance(probes, (int, np.integer))
            or probes < 1
            or not 0 <= far < 1
        ):
            raise ValueError("Expected at least two identities, positive probes and 0 <= far < 1")
        self.n, self.probes, self.far = int(n), int(probes), float(far)
        self.total = self.n * (self.n - 1) * self.probes
        self._keep = min(self.total, max(4096, 4 * (int(self.total * self.far) + 1)))
        self._added = 0
        self._genuine = np.empty((self.probes, self.n))
        self._cost = np.empty(0)
        self._i = np.empty(0, dtype=np.intp)
        self._j = np.empty(0, dtype=np.intp)

    def add(self, scores):
        """Pool the highest impostors, allowing every one to come from one view."""
        if self._added == self.probes:
            raise ValueError("Too many probe matrices")
        scores = np.asarray(scores, dtype=np.float64)
        if scores.shape != (self.n, self.n) or not np.isfinite(scores).all():
            raise ValueError("Expected a finite square score matrix of the declared size")

        # The block selector caches four times its requested budget. Ask for
        # enough from EACH view to recover the global top _keep exactly.
        pairs = self.n * (self.n - 1)
        part = _Tail(scores, self._keep / (4 * pairs))
        if len(part.cost) < min(self._keep, pairs):
            raise RuntimeError("Incomplete single-view impostor tail")
        cost = np.concatenate((self._cost, part.cost))
        order = np.argsort(cost)[: self._keep]
        self._cost = cost[order]
        self._i = np.concatenate((self._i, part.i))[order]
        self._j = np.concatenate((self._j, part.j))[order]
        self._genuine[self._added] = scores.diagonal()
        self._added += 1

    def _ready(self):
        if self._added != self.probes:
            raise ValueError("Missing probe matrices")

    @property
    def genuine(self):
        """Diagonal scores in [probe, identity] order."""
        self._ready()
        return self._genuine

    def cut(self):
        """First excluded impostor on the observed roster. Accept strictly above."""
        self._ready()
        return float(-self._cost[int(self.total * self.far)])

    def _prefix(self, threshold):
        if np.isnan(threshold):
            raise ValueError("Undefined threshold")
        if len(self._cost) < self.total and threshold < -self._cost[-1]:
            raise ValueError("Insufficient impostor tail for transferred threshold")
        return np.searchsorted(self._cost, -threshold, side="left")

    def far_at(self, threshold):
        """Exact observed FAR, rejecting all ties at the supplied threshold."""
        self._ready()
        return float(self._prefix(threshold) / self.total)

    def by_template(self, threshold):
        """Count accepted impostors by enrolled column at one pooled cutoff."""
        self._ready()
        return np.bincount(self._j[: self._prefix(threshold)], minlength=self.n)

    def narrower(self, far):
        """Reuse a completed, wider tail for a smaller false-accept budget."""
        self._ready()
        if not 0 <= far <= self.far:
            raise ValueError("Expected a narrower FAR")
        part = Tail(self.n, self.probes, far)
        part._genuine = self._genuine
        part._added = self._added
        part._cost = self._cost[: part._keep]
        part._i = self._i[: part._keep]
        part._j = self._j[: part._keep]
        return part

    def _boundary(self, w, pairs):
        mass = np.cumsum(w[self._i] * w[self._j])
        allowed = int(self.far * (pairs * self.probes))
        if mass[-1] <= allowed:
            raise ValueError("Insufficient impostor tail for resampled boundary")
        return -self._cost[np.searchsorted(mass, allowed, side="right")], mass

    def _tar(self, w, threshold):
        return (self._genuine > threshold).sum(axis=0) @ w / self._genuine.size


def compare(cal_base, cal_alt, test_base, test_alt, *, repeats=2000, seed=317, alpha=0.05):
    """Paired percentile intervals for alternate minus baseline as fractions.

    Draw disjoint calibration and test rosters independently. Within each
    split, each resampled identity carries all its probes and its template
    across both methods. ROC uses the test budget. TAR and FAR use cutoffs
    refitted on each calibration draw.
    """
    if not 0 < alpha < 1:
        raise ValueError("Expected 0 < alpha < 1")
    if not isinstance(repeats, (int, np.integer)) or repeats < 1:
        raise ValueError("Expected a positive integer repeat count")
    for base, alt in ((cal_base, cal_alt), (test_base, test_alt)):
        base._ready()
        alt._ready()
        if (base.n, base.probes) != (alt.n, alt.probes):
            raise ValueError("Mismatched paired identity or probe counts")
        if base.far != cal_base.far or alt.far != cal_base.far:
            raise ValueError("All tails must use the same FAR")

    methods = ((cal_base, test_base), (cal_alt, test_alt))
    rng = np.random.default_rng(seed)
    rates = np.empty((repeats, 2, 3))
    for draw in range(repeats):
        wc, nc = _draw(rng, cal_base.n)
        wt, nt = _draw(rng, test_base.n)
        for j, (cal, test) in enumerate(methods):
            fixed, _ = cal._boundary(wc, nc)
            matched, mass = test._boundary(wt, nt)
            stop = test._prefix(fixed)
            rates[draw, j] = (
                test._tar(wt, matched),
                test._tar(wt, fixed),
                (mass[stop - 1] if stop else 0) / (nt * test.probes),
            )
    limits = np.quantile(rates[:, 1] - rates[:, 0], [alpha / 2, 1 - alpha / 2], axis=0)
    return {
        f"{metric}_{bound}": float(limits[i, j])
        for i, bound in enumerate(("low", "high"))
        for j, metric in enumerate(("roc", "tar", "far"))
    }
