"""Exploratory change in graph support on CFP, with fixed fitting images."""

import argparse
from pathlib import Path

import numpy as np

from ..reviews.teacher_study.analysis.benchmark import write
from ..reviews.teacher_study.analysis.cfp import load
from ..reviews.teacher_study.analysis.compact_eval import contrasts, evaluate, scores
from ..reviews.teacher_study.analysis.compact_head import CompactHead
from . import metric_head


def models(x, width=128):
    fitted = metric_head.fit([x], width=width)
    heads = {k: fitted[k] for k in ("graph", "wccn", "shuffle", "pca", "full")}
    heads["full_wccn"] = metric_head.fit([x], width=x.shape[-1])["wccn"]
    for name, matrix, center in metric_head.teacher.references([x], width):
        if name in ("raw", "lda1"):
            heads[name] = CompactHead(matrix, center)
    # Keep all 14 samples and the same class center, changing only who can vote.
    x = x / np.linalg.norm(x, axis=2, keepdims=True)
    order = np.random.default_rng(881).permuted(
        np.broadcast_to(np.arange(14), x.shape[:2]), axis=1
    )
    y = x[np.arange(len(x))[:, None], order]
    groups = np.split(y, [4, 8, 11], axis=1)
    smoothed = []
    for group in groups:
        p = next(p for k, p in metric_head.teacher.walk_blocks(group) if k == "one")
        smoothed.append(p @ group)
    w = metric_head._unit_trace(metric_head._within(x))
    g = metric_head._unit_trace(metric_head._within(np.concatenate(smoothed, 1)))
    axes = heads["pca"].matrix.astype(float)
    heads["restricted"] = metric_head._head(axes, (2 * w + g) / 3, heads["pca"].offset)
    return heads


def run(cfp, out):
    points, deltas = [], []
    for name, panel in load(cfp).items():
        cal, train, check = np.split(panel.z, 3)
        samples = {}
        for method, head in models(train).items():
            stats, samples[method] = evaluate(
                scores(head.encode(cal)), scores(head.encode(check)), reps=2000
            )
            points.append(
                {
                    "encoder": name,
                    "method": method,
                    "width": head.matrix.shape[1],
                    **stats,
                }
            )
        for left, right in (
            ("graph", "restricted"),
            ("graph", "wccn"),
            ("graph", "shuffle"),
            ("graph", "pca"),
            ("graph", "raw"),
            ("graph", "lda1"),
            ("full", "full_wccn"),
            ("full", "raw"),
        ):
            deltas.append(
                {
                    "encoder": name,
                    "lhs": left,
                    "rhs": right,
                    **contrasts(samples, (left,), (right,)),
                }
            )
    write(out / "scores.csv", points)
    write(out / "contrasts.csv", deltas)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cfp", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    run(**vars(parser.parse_args()))
