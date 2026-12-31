"""Two separate calibration rosters, one claim at a time. Larger is better."""

import argparse
from pathlib import Path

import numpy as np

from .benchmark import rates, write
from .cfp import load, scores


def tail_count(sorted_values, s):
    return len(sorted_values) - np.searchsorted(sorted_values, s, side="left")


def rectangular_ranks(cal, q, e, test):
    """Return conservative ranks in the augmented array, query row and template column."""
    m, n = cal.shape
    r, s = test.shape
    if q.shape != (r, n) or e.shape != (m, s) or min(m, n, r, s) < 1:
        raise ValueError("Expected calibration, query, enrollment and trial blocks")
    if not all(np.isfinite(x).all() for x in (cal, q, e, test)):
        raise ValueError("Nonfinite")
    query_rank = 1 + np.stack(
        [tail_count(np.sort(c), row) for c, row in zip(q, test, strict=True)]
    )
    enroll_rank = 1 + np.stack(
        [tail_count(np.sort(c), row) for c, row in zip(e.T, test.T, strict=True)],
        axis=1,
    )
    global_rank = tail_count(np.sort(cal.ravel()), test) + query_rank + enroll_rank - 1
    return global_rank, query_rank, enroll_rank


def decisions(matrix, m, n, denom):
    """The first m labels supply query controls; the next n supply enrollments."""
    start = m + n
    cal = matrix[:m, m:start]
    t = matrix[start:, start:]
    r, q, e = rectangular_ranks(cal, matrix[start:, m:start], matrix[:m, start:], t)
    k = (m + 1) * (n + 1) // denom
    frozen = np.sort(cal.ravel())[-1 - m * n // denom]
    return {
        "fixed": t > frozen,
        "rect": r <= k,
        "rect_cap1": (r <= k) & (q == 1) & (e == 1),
    }


def analyze(panel):
    rows = []
    m = n = 102
    for model, all_data in panel.items():
        for role in ("profile", "frontal"):
            # Pose centering sees only the 100 fit labels. Scores are pointwise in each pair.
            methods, _ = scores(all_data[:100], all_data[100:], role)
            for den in (10000, 1000):
                for key in ("M", "S", "F", "heat"):
                    series = [
                        decisions(z, m, n, den) for draw in methods[key] for z in draw
                    ]
                    mats = {k: np.stack([d[k] for d in series]) for k in series[0]}
                    baseline = np.diagonal(mats["fixed"], axis1=-2, axis2=-1)
                    for rule, a in mats.items():
                        rows.append(
                            dict(
                                encoder=model,
                                probe=role,
                                method=key,
                                denom=den,
                                rule=rule,
                                budget=(m + 1) * (n + 1) // den,
                                **rates(a, baseline),
                            )
                        )
            del methods
    return rows


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("cache", type=Path)
    p.add_argument("output", type=Path)
    args = p.parse_args()
    write(args.output / "rectangle.csv", analyze(load(args.cache)))
