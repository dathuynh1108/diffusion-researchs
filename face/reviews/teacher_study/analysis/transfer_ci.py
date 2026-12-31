"""Pointwise paired intervals conditional on the fitted linear map."""

import argparse
from pathlib import Path

import numpy as np

from .benchmark import write
from .cfp import load
from .intervals import estimate, thresholds, weights
from .transfer import fit_heads, matrices


def run(panel):
    rng = np.random.default_rng(17304)
    wc, wt = weights(204, 2000, rng), weights(170, 2000, rng)
    rows = []
    for model, views in panel.items():
        z = views.z
        heads = fit_heads(z[:100])
        cal = dict(matrices(z[100:304], heads))
        for case, b in matrices(z[304:], heads):
            for rule, source, w in [("roc", b, wt), ("transfer", cal[case], wc)]:
                m, base = (
                    ("profile", "baseline")
                    if case == "linear"
                    else ("add_profile", "add_front")
                )
                for den in (10000, 1000):
                    scores = [
                        estimate(b[k], wt, thresholds(source[k], w, den))
                        for k in (m, base)
                    ]
                    diff = (scores[0] - scores[1]) * [100, 1e6]
                    lo, hi = np.quantile(diff[1:], [0.025, 0.975], axis=0)
                    rows.append(
                        {
                            "encoder": model,
                            "case": case,
                            "rule": rule,
                            "denom": den,
                            "method": m,
                            "base": base,
                            "tar_pp": diff[0, 0],
                            "lo": lo[0],
                            "hi": hi[0],
                            "far_ppm": diff[0, 1],
                            "far_lo": lo[1],
                            "far_hi": hi[1],
                        }
                    )
    return rows


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("cache", type=Path)
    p.add_argument("output", type=Path)
    args = p.parse_args()
    write(args.output / "transfer_ci.csv", run(load(args.cache)))
