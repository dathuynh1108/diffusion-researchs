"""Check two fixed changes to the squared projection on the previously scored MBF panels."""

import argparse
import csv
from pathlib import Path

import numpy as np
import torch

from . import axis_model, local_replication, pose_data
from .axis_intervals import Tail
from .connectivity_eval import _write
from .local_cfp import roster
from .pose_templates import unit
from .score import read, require

PRIOR = Path("face/reviews/local")
METHODS = ("mean", "spread", "full", "half", "variance")


def scores(mean, d2, cosine):
    """Variance is the population variance of the two endpoint cosines."""
    spread = mean - 0.1 * cosine
    yield "mean", mean
    yield "spread", spread
    yield "full", spread + d2
    yield "half", spread + 0.5 * d2
    yield "variance", spread + (0.5 * (1 - cosine)) * d2


def evaluate(queries, a, b):
    """Pool separate probes for one ROC per method, with no pooling of features."""
    n = len(a)
    require(queries.shape[1:] == a.shape == b.shape, "Mismatched gallery")
    center, axis = unit(a + b), unit(a - b)
    cosine = (a * b).sum(1)
    tails = {name: Tail(n, probes=len(queries)) for name in METHODS}
    for q in queries:
        for name, matrix in scores(q @ center.T, (q @ axis.T) ** 2, cosine):
            tails[name].add(matrix)
        del matrix

    accepted = {k: t.genuine > t.cut() for k, t in tails.items()}
    rows = []
    for name, tail in tails.items():
        cut = tail.cut()
        fa = tail.by_template(cut)
        require(fa.sum() == tail.total // 10_000, "Tie at the ROC boundary")
        hit = accepted[name]
        row = {
            "method": name,
            "cut": cut,
            "probes": hit.size,
            "impostors": tail.total,
            "fa": int(fa.sum()),
            "ta": int(hit.sum()),
            "tar": float(hit.mean()),
            "mean_c": float(cosine.mean()),
            "mean_c_at_fa": float(fa @ cosine / fa.sum()) if fa.sum() else None,
            "negative_c": int((cosine < 0).sum()),
        }
        for key in ("mean", "spread"):
            row["fixed_vs_" + key] = int((hit & ~accepted[key]).sum())
            row["lost_vs_" + key] = int((~hit & accepted[key]).sum())
        rows.append(row)
    return rows


def prior_counts():
    """Verify all three original rules down to the paired counts in every draw."""
    expected = {}
    with (PRIOR / "axis/decisions.csv").open(encoding="utf-8") as f:
        for r in csv.DictReader(f):
            if (r["model"], r["selection"], r["rule"]) == ("mbf", "extent", "roc"):
                expected["extent", 1, r["method"]] = tuple(
                    int(r[k])
                    for k in ("queries", "impostors", "false_accepts", "correct", "fix", "broken")
                )
    with (PRIOR / "axis_cfp/draws.csv").open(encoding="utf-8") as f:
        for r in csv.DictReader(f):
            if r["model"] == "MBF" and float(r["target_far"]) == 1e-4:
                method = "spread" if r["method"] == "mean_c" else r["method"]
                expected[r["probe"], int(r["draw"]), method] = tuple(
                    int(r[k])
                    for k in (
                        "genuine",
                        "roc_impostors",
                        "roc_fa",
                        "roc_ta",
                        "roc_fixed",
                        "roc_lost",
                    )
                )
    return expected


def panels():
    meta, geometry, vectors = local_replication.load()
    require(meta == read(PRIOR / "axis/metadata.json")["source"], "Different prior panel")
    g = axis_model.gallery(vectors["mbf"], geometry, "extent")
    require(g.queries.shape[:2] == (8, 3999), "Different probe roster")
    del vectors
    yield "extent", 1, evaluate(g.queries, g.photos[:, 0], g.photos[:, 1])
    del g
    info, _, _, groups = pose_data.load()
    z = unit(pose_data.features("MBF", info).astype(float))
    for draw in range(1, 21):
        probes, refs, _, _ = roster(groups, draw)
        require(len(refs) == 447, "Changed CFP roster")
        for i, probe in enumerate(("frontal", "profile")):
            yield probe, draw, evaluate(z[probes[:, i]][None], z[refs[:, 0]], z[refs[:, 1]])


def summary(rows):
    for probe in ("extent", "frontal", "profile"):
        for method in METHODS:
            group = [r for r in rows if r["probe"] == probe and r["method"] == method]
            fields = ("probes", "impostors", "fa", "ta")
            total = {k: sum(r[k] for r in group) for k in fields}
            row = {
                "probe": probe,
                "method": method,
                "draws": len(group),
                **total,
                "tar": total["ta"] / total["probes"],
                "far": total["fa"] / total["impostors"],
            }
            for key in ("mean", "spread"):
                fixed = np.array([r["fixed_vs_" + key] for r in group])
                lost = np.array([r["lost_vs_" + key] for r in group])
                row["fixed_vs_" + key] = int(fixed.sum())
                row["lost_vs_" + key] = int(lost.sum())
                row["net_vs_" + key] = int((fixed - lost).sum())
                row["wins_vs_" + key] = int((fixed > lost).sum())
                row["losses_vs_" + key] = int((fixed < lost).sum())
            yield row


def run(output):
    torch.set_num_threads(2)
    if any((output / name).exists() for name in ("draws.csv", "summary.csv")):
        raise FileExistsError(output)
    expected, rows = prior_counts(), []
    for probe, draw, results in panels():
        for row in results:
            if row["method"] in ("mean", "spread", "full"):
                keys = ("probes", "impostors", "fa", "ta", "fixed_vs_mean", "lost_vs_mean")
                require(
                    tuple(row[k] for k in keys) == expected[probe, draw, row["method"]],
                    "Did not reproduce prior counts",
                )
            rows.append({"probe": probe, "draw": draw, **row})
    output.mkdir(parents=True, exist_ok=True)
    _write(output / "draws.csv", rows)
    _write(output / "summary.csv", list(summary(rows)))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=Path("face/reviews/robust/shape"))
    run(**vars(parser.parse_args()))
