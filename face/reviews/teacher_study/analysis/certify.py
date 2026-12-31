"""High-probability calibration-list bounds for fixed pair scores and i.i.d. roles.

Input sizes count different owners, never the number of pair scores or photos.
An independent training set is assumed. This is research code, not a validation
of these assumptions or of any particular deployment.
"""

import argparse
from math import comb, floor, isfinite
from pathlib import Path

import numpy as np

from .benchmark import write
from .moments import certificate
from .rectangle import rectangular_ranks


def certified_k(m, alpha=1e-4, delta=0.05, *, n=None):
    """Number of accepted ranks sufficient by the all-k moment upper bound."""
    if not 0 < alpha < 1 or not isfinite(alpha):
        raise ValueError("Invalid risk")
    if any(type(v) is not int or v < 1 for v in ((m,) if n is None else (m, n))):
        raise ValueError("Positive integer calibration counts required")
    return floor(alpha / certificate(m, delta, n))


def accepted_rectangle(
    cal, query_controls, enrolled_controls, trial, alpha=1e-4, delta=0.05
):
    """Rows are queries, columns enrollments. Each trial considered separately."""
    n, m = cal.shape
    k = certified_k(m, alpha, delta, n=n)
    rank, *_ = rectangular_ranks(cal, query_controls, enrolled_controls, trial)
    return rank <= k


def accepted_symmetric(control_upper, a, b, trial, alpha=1e-4, delta=0.05):
    """A single acceptance. The control vector contains each unordered pair once."""
    m = len(a)
    if (
        np.shape(a) != (m,)
        or np.shape(b) != (m,)
        or np.shape(control_upper) != (comb(m, 2),)
    ):
        raise ValueError("Check control count and two incident vectors")
    if not isfinite(trial) or not all(
        np.isfinite(v).all() for v in (control_upper, a, b)
    ):
        raise ValueError("Finite scores expected")
    k = certified_k(m, alpha, delta)
    rank = 1 + sum(
        np.count_nonzero(np.asarray(v) >= trial) for v in (control_upper, a, b)
    )
    return bool(rank <= k)


def design():
    rows = []
    for case in ("symmetric", "rectangle"):
        for m in (
            99,
            102,
            140,
            145,
            199,
            204,
            291,
            299,
            304,
            461,
            462,
            500,
            1000,
            2000,
            5000,
        ):
            n = m if case == "rectangle" else None
            pairs = (n + 1) * (m + 1) if n else comb(m + 2, 2)
            for reciprocal in (10000, 1000):
                alpha = 1 / reciprocal
                k = certified_k(m, alpha, 0.05, n=n)
                rows.append(
                    {
                        "case": case,
                        "owners_per_role": m,
                        "owners_total": m + (n or 0),
                        "pairs_after_augmentation": pairs,
                        "alpha": alpha,
                        "delta": 0.05,
                        "k_marginal": pairs // reciprocal,
                        "k_certified": k,
                        "mean_no_ties": k / pairs,
                        "upper95": k * certificate(m, 0.05, n),
                    }
                )
    return rows


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("output", type=Path)
    args = p.parse_args()
    write(args.output / "sizes.csv", design())
