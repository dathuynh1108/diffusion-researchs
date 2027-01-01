"""Post-lock score decomposition at equal FA count on MUCT and FEI.

The two hybrid log-TARs mix score distributions on the observed cosine scale.
A monotone score change for just one verifier preserves both native ROC curves
but can change both hybrids. Their Shapley contributions are descriptive only.
"""

import argparse
from pathlib import Path

import numpy as np

from . import channel_transfer as transfer
from . import image_train, metric_study
from .channel_conditions import REPORT, row, verify


def split_scores(scores):
    same = np.eye(len(scores), dtype=bool)
    return scores[same].ravel(), scores[~same].ravel()


def area(genuine, negatives):
    ranks = np.searchsorted(np.sort(-negatives), -genuine, side="right")
    return -np.log10(np.clip(1000 * ranks / len(negatives), 0.1, 1)).mean()


def operating_point(genuine, negatives):
    k = len(negatives) // 1000
    if k == 0:
        raise ValueError("At least 1000 impostors required")
    cut = -np.partition(-negatives, k)[k]
    true, false = genuine > cut, negatives > cut
    if false.sum() != k:
        raise ValueError("Boundary tie prevents an exact equal-FA comparison")
    low = len(genuine) // 5
    stats = {
        "tp": int(true.sum()),
        "cut": cut,
        "genuine_mean": genuine.mean(),
        "bottom20": np.partition(genuine, low - 1)[:low].mean(),
        "top_fa": negatives[false].mean(),
        "log_tar": area(genuine, negatives),
        "roc": true.mean(),
    }
    return stats, true, false


def compare(base, channel):
    if base.shape != channel.shape:
        raise ValueError("The two score arrays must have the same ordering and shape")
    g0, n0 = split_scores(base)
    g1, n1 = split_scores(channel)
    a, t0, f0 = operating_point(g0, n0)
    b, t1, f1 = operating_point(g1, n1)
    v00, v11 = a["log_tar"], b["log_tar"]
    v10, v01 = area(g1, n0), area(g0, n1)
    return {
        "genuine": len(g0),
        "impostors": len(n0),
        "fa_budget": int(f0.sum()),
        "rescued": int((t1 & ~t0).sum()),
        "lost": int((t0 & ~t1).sum()),
        "fa_overlap": int((f0 & f1).sum()),
        "fa_replaced": int((f1 & ~f0).sum()),
        "fa_symmetric_difference": int((f0 ^ f1).sum()),
        "channel_genuine_matched_neg": v10,
        "matched_genuine_channel_neg": v01,
        "shapley_genuine": (v10 - v00 + v11 - v01) / 2,
        "shapley_impostor": (v01 - v00 + v11 - v10) / 2,
        **{f"matched_{k}": a[k] for k in a},
        **{f"channel_{k}": b[k] for k in b},
        **{f"delta_{k}": b[k] - a[k] for k in a},
    }


def replay(runs, panel, seed):
    metadata = row(REPORT / "layers/audit.csv", panel=panel, seed=seed)
    if metadata["features"] != image_train.sha(
        runs / f"quality/layers/{panel}-{seed}.npz"
    ):
        raise ValueError("Different layer cache")
    z, u = transfer.features(runs, panel, seed)
    train, _, test = transfer.split(panel)
    keep, _, mask = transfer.layout(panel, None)
    locked = {}
    matrices = []
    for method in transfer.PRIMARY:
        record = row(
            REPORT / panel / "points.csv", held="all", method=method, seed=seed
        )
        strength = int(record["strength"])
        model = transfer.fit(z[train][:, :, keep], u[train][:, :, keep], method)
        matrices.append(
            transfer.pairs(model.encode(z[test, 0], u[test, 0], strength), mask)
        )
        locked[method] = record
    result = compare(*matrices)
    for method, record in locked.items():
        verify(record, {k: result[method + "_" + k] for k in ("log_tar", "roc")})
        verify(record, {k: result[k] for k in ("genuine", "impostors")})
        result[method + "_strength"] = int(record["strength"])
    return result


def run(runs, out):
    points, summary = [], []
    for panel in ("muct", "fei"):
        results = [replay(runs, panel, s) for s in image_train.SEEDS]
        for s, stats in zip(image_train.SEEDS, results, strict=True):
            points.append({"panel": panel, "seed": s, **stats})
        avg = {k: np.mean([r[k] for r in results]) for k in results[0]}
        verify(
            row(REPORT / panel / "effects.csv", group="main", other="matched"),
            {k: avg["delta_" + k] for k in ("log_tar", "roc")},
        )
        summary.append({"panel": panel, **avg})
    out.mkdir(parents=True)
    metric_study._save(out / "points.csv", points)
    metric_study._save(out / "means.csv", summary)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--runs", type=Path, default=Path("runs"))
    parser.add_argument("--out", type=Path, required=True)
    run(**vars(parser.parse_args()))
