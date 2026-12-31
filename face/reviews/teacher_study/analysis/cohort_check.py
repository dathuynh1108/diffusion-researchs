"""Inspect the effective sample and learned scores after hard weighting."""

import argparse
from pathlib import Path

import numpy as np

from .benchmark import cutoff, write
from .cfp import load
from .learn_cohort import fit, matrices


def run(panel):
    rows = []
    for key, v in panel.items():
        z = v.z
        model = fit(z[:100])
        s = matrices(z[:100], model)["baseline"]
        pos = np.eye(100, dtype=bool)
        w = np.where(pos, 0.0, np.exp(25 * s))
        w /= w.sum()
        cal = matrices(z[100:304], model)["hard_logit"]
        te = matrices(z[304:], model)
        h = te["hard_logit"]
        c = te["baseline"]
        neg = ~np.eye(170, dtype=bool)
        coef = model[1]["hard_logit"][1][0]
        for rule, t in [("roc", cutoff(h, 10000)), ("transfer", cutoff(cal, 10000))]:
            fa = (h > t) & neg
            rows.append(
                {
                    "encoder": key,
                    "rule": rule,
                    "fit_avg_true": s[..., pos].mean(),
                    "weighted_neg": (w * s).sum(),
                    "ess": 1 / (w * w).sum(),
                    "max_pair": w.sum((0, 1)).max(),
                    "max_row": w.sum((0, 1, 3)).max(),
                    "max_column": w.sum((0, 1, 2)).max(),
                    "slope_raw": model[1]["logit"][1][0],
                    "slope_hard": coef,
                    "std_cos": (coef * c)[..., neg].std(),
                    "std_other": (h - coef * c)[..., neg].std(),
                    "std_logit": h[..., neg].std(),
                    "fa": fa.sum(),
                    "peak_probe": fa.sum((0, 3)).max(),
                    "peak_enrollment": fa.sum((1, 2)).max(),
                    "active_probe": fa.any((0, 3)).sum(),
                    "active_enrollment": fa.any((1, 2)).sum(),
                    "cosine_fa": c[fa].mean(),
                }
            )
    return rows


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("cache", type=Path)
    p.add_argument("output", type=Path)
    args = p.parse_args()
    write(args.output / "cohort_check.csv", run(load(args.cache)))
