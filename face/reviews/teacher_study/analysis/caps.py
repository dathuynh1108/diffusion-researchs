"""Enrollment-capped rectangular ranks. Queries in rows, enrollments in columns."""

import argparse
from pathlib import Path

import numpy as np

from .benchmark import rates, write
from .cfp import load, scores
from .rectangle import rectangular_ranks, tail_count


def quota_decisions(cal, q, e, t, denominator):
    m, n = cal.shape
    k = (m + 1) * (n + 1) // denominator
    return select_by_rank(cal, q, e, t, k)


def select_by_rank(cal, q, e, t, k):
    global_rank, _, column_rank = rectangular_ranks(cal, q, e, t)
    maxima = np.maximum(q, cal.max(0)[None, :])
    rank = 1 + np.stack(
        [tail_count(np.sort(x), y) for x, y in zip(maxima, t, strict=True)]
    )
    # A tied maximum is never selected. Its score still uses a budget slot.
    return {
        "rect": global_rank <= k,
        "cap_only": column_rank == 1,
        "intersect": (global_rank <= k) & (column_rank == 1),
        "refill": (rank <= k) & (column_rank == 1),
    }


def run(panel):
    rows = []
    for name, views in panel.items():
        z, c = scores(views[:100], views[100:], "profile")
        low = c[:, 204:] <= np.quantile(c[:, :204], 0.2)
        for key in ("M", "S", "D", "F"):
            blocks = [
                quota_decisions(
                    x[:102, 102:204],
                    x[204:, 102:204],
                    x[:102, 204:],
                    x[204:, 204:],
                    1000,
                )
                for draw in z[key]
                for x in draw
            ]
            ref = np.stack([x["rect"] for x in blocks]).diagonal(axis1=-2, axis2=-1)
            for method in blocks[0]:
                b = np.stack([x[method] for x in blocks])
                low_mask = low.repeat(3, axis=0)
                low_tp = int((b.diagonal(axis1=-2, axis2=-1) & low_mask).sum())
                rows.append(
                    dict(
                        encoder=name,
                        method=key,
                        rule=method,
                        **rates(b, ref),
                        low_tp=low_tp,
                        low_fa=int((b & low_mask[:, None, :]).sum()) - low_tp,
                        low_n=int(low_mask.sum()),
                    )
                )
            del blocks
        del z
    return rows


def stress():
    """Synthetic hub counterexample. Every array gets the same 10 null slots."""
    rng = np.random.default_rng(218)
    rows = []
    for shift in (0.0, 2.5):
        n = 103
        counts = {k: np.zeros(5) for k in ("rect", "intersect", "refill")}
        trials = 4000
        for _ in range(trials):
            # One random high-scoring enrollment column in this null array.
            j = rng.integers(n)
            a = rng.standard_normal((n, n))
            a[:, j] += shift
            # Hypothetical positive replaces the null score at a single uniform location.
            r, c = rng.integers(n, size=2)
            top = np.argmax(a, axis=0)
            maxima = a[top, np.arange(n)]
            global_cut = np.partition(a.ravel(), -10)[-10]
            cap_cut = np.partition(maxima, -10)[-10]
            g = a >= global_cut
            best = a == maxima
            # Under the alternative the true match score is not shifted by enrollment type.
            a[r, c] = rng.normal(4, 1)
            ok = np.count_nonzero(a >= a[r, c]) <= 10
            local = a[r, c] >= a[:, c].max()
            filled = local and np.count_nonzero(a.max(0) >= a[r, c]) <= 10
            for label, mask, hit in (
                ("rect", g, ok),
                ("intersect", g & best, ok and local),
                ("refill", best & (maxima >= cap_cut), filled),
            ):
                counts[label] += np.array(
                    [
                        mask.sum(),
                        mask[:, j].sum(),
                        mask.sum(0).max(),
                        hit,
                        mask[:, j].sum() > 1,
                    ]
                )
        for label, (a, b, c, h, p) in counts.items():
            rows.append(
                {
                    "shift": shift,
                    "rule": label,
                    "trials": trials,
                    "avg_accepted": a / trials,
                    "null_far": a / trials / n**2,
                    "hub_far": b / trials / n,
                    "mean_max_count": c / trials,
                    "true_accept": h / trials,
                    "hub_over_one": p / trials,
                }
            )
    return rows


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("cache", type=Path)
    p.add_argument("output", type=Path)
    args = p.parse_args()
    write(args.output / "stress.csv", stress())
    write(args.output / "caps.csv", run(load(args.cache)))
