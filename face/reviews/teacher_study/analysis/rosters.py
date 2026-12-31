"""Post-hoc role reassignment within the 204 calibration identities, CFP profiles.

Roster 0 reproduces the original split. Each odd/even pair reverses the roles
of the same two random halves. These are paired perturbations of one cohort,
not fresh samples. Only aggregate outcomes leave run().
"""

import numpy as np

from .benchmark import cutoff, rates
from .caps import quota_decisions
from .cfp import scores


def partitions():
    rng = np.random.default_rng(18463)
    yield np.arange(102), np.arange(102, 204)
    for _ in range(6):
        a, b = rng.permutation(204).reshape(2, 102)
        yield a, b
        yield b, a


def decisions(cal, q, e, test, denom):
    """Score a stack of disjoint rectangles, one per draw and probe position."""
    draws, m, n = cal.shape
    k = (m + 1) * (n + 1) // denom
    if not 1 <= k <= m * n:
        raise ValueError("Expected a nonzero rank within the calibration rectangle")
    if (
        test.ndim != 3
        or q.shape != (draws, test.shape[1], n)
        or e.shape != (draws, m, test.shape[2])
        or test.shape[0] != draws
    ):
        raise ValueError("Inconsistent draw or roster sizes")
    if not all(np.isfinite(x).all() for x in (cal, q, e, test)):
        raise ValueError("Nonfinite score")
    # The fixed empirical cutoff and the k-th largest control can differ by
    # one tail slot. Both reject all ties at the boundary.
    tails = np.sort(cal.reshape(draws, -1), axis=1)
    pooled = cal.size // denom
    masks = {
        "fixed": test > tails[:, -1 - m * n // denom, None, None],
        "pooled": test > np.partition(cal.ravel(), -1 - pooled)[-1 - pooled],
        "cal_rank": test > tails[:, -k, None, None],
    }
    if k == 1:
        # Strictly largest in the augmented array. Both caps are redundant.
        masks["rect"] = (
            masks["cal_rank"]
            & (test > q.max(axis=2, keepdims=True))
            & (test > e.max(axis=1, keepdims=True))
        )
    else:
        parts = [
            quota_decisions(a, b, c, t, denom)
            for a, b, c, t in zip(cal, q, e, test, strict=True)
        ]
        for key in ("rect", "intersect", "refill"):
            masks[key] = np.stack([p[key] for p in parts])
    return masks


def _counts(mask, original, low):
    # fixed/lost are genuine transitions against the SAME rule on roster 0.
    hit = mask.diagonal(axis1=1, axis2=2)
    ref = original.diagonal(axis1=1, axis2=2)
    low_tp = int((hit & low).sum())
    result = rates(mask, ref)
    return {
        **result,
        "changed_fa": int((mask ^ original).sum()) - result["fixed"] - result["lost"],
        "low_n": int(low.sum()),
        "low_tp": low_tp,
        "low_fa": int((mask & low[:, None, :]).sum()) - low_tp,
    }


def run(panel) -> list[dict]:
    rows = []
    for encoder, data in panel.items():
        values, c = scores(data[:100], data[100:], "profile")
        low = np.repeat(c[:, 204:] <= np.quantile(c[:, :204], 0.2), 3, axis=0)
        for method in ("M", "S", "F"):
            z = values[method]
            z = z.reshape(-1, *z.shape[-2:])
            trial = z[:, 204:, 204:]
            for denom in (10000, 1000):
                for index, (a, b) in enumerate(partitions()):
                    masks = decisions(
                        z[:, a[:, None], b],
                        z[:, 204:, b],
                        z[:, a, 204:],
                        trial,
                        denom,
                    )
                    if index == 0:
                        # The full 204-person transfer cutoff is partition invariant.
                        masks["pooled204"] = trial > cutoff(z[:, :204, :204], denom)
                        original = masks
                    for rule, mask in masks.items():
                        rows.append(
                            dict(
                                encoder=encoder,
                                probe="profile",
                                method=method,
                                denom=denom,
                                roster=index,
                                rule=rule,
                                **_counts(mask, original[rule], low),
                            )
                        )
        del values
    return rows
