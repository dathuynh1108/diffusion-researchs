"""Compare pose contrasts only where two template-mean scores are nearly tied."""

import argparse
from pathlib import Path

import numpy as np

from .connectivity_eval import _write
from .pose_contrast import matrices
from .pose_data import ROOT, SEED, features, load
from .pose_repeat import sample
from .pose_templates import unit


def nearest(scores):
    gap = scores.diagonal()[:, None] - scores
    dist = np.abs(gap)
    np.fill_diagonal(dist, np.inf)
    neg = dist.argmin(1)
    rows = np.flatnonzero(dist.min(1) < 0.005)
    return rows, neg[rows]


def shortlist(scores):
    top = np.argsort(-scores, axis=1, kind="stable")[:, :2]
    i = np.arange(len(top))
    active = scores[i, top[:, 0]] - scores[i, top[:, 1]] < 0.005
    return i[active], top[active, 0], top[active, 1]


def measure(z, groups, draws=20):
    rows = []
    anchors = set()
    gated = set()
    for draw in range(1, draws + 1):
        people = [p for fold in sample(groups, SEED + draw) for p in fold]
        f = np.stack([x[:2] for x, _ in people])
        p = np.stack([x[:2] for _, x in people])
        values = matrices(z[f[:, 0]], z[p[:, 0]], z[f[:, 1]], z[p[:, 1]])
        for direction in range(2):
            if direction:
                values = {k: v.T for k, v in values.items()}
            a, n = nearest(values["mean"])
            anchors.update(a)
            i, left, right = shortlist(values["mean"])
            gated.update(i)
            direct = values["mean"].argmax(1)
            for method, m in values.items():
                diff = m[a, a] - m[a, n]
                winner = np.where(m[i, right] > m[i, left], right, left)
                rows.append(
                    {
                        "draw": draw,
                        "direction": direction,
                        "method": method,
                        "triples": len(a),
                        "wins": int((diff > 0).sum()),
                        "ties": int((diff == 0).sum()),
                        "eligible": len(i),
                        "changed": int((winner != left).sum()),
                        "gains": int(((winner == i) & (left != i)).sum()),
                        "losses": int(((winner != i) & (left == i)).sum()),
                        "direct": int((direct == np.arange(len(direct))).sum()),
                    }
                )
    for method in values:
        part = [r for r in rows if r["method"] == method]
        counts = {
            k: sum(r[k] for r in part)
            for k in ("triples", "wins", "ties", "eligible", "changed", "gains", "losses", "direct")
        }
        yield {
            "method": method,
            "anchors": len(anchors),
            "eligible_anchors": len(gated),
            "gated_rank1": (counts["direct"] + counts["gains"] - counts["losses"])
            / (len(people) * 2 * draws),
            "probes": len(people) * 2 * draws,
            **counts,
            "accuracy": (counts["wins"] + 0.5 * counts["ties"]) / counts["triples"]
            if counts["triples"]
            else None,
        }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=ROOT / "contrast/ties.csv")
    args = parser.parse_args()
    info, _, _, groups = load()
    args.output.parent.mkdir(parents=True, exist_ok=True)
    _write(
        args.output,
        [
            {"model": name, **r}
            for name in ("MBF", "A0_frozen")
            for r in measure(unit(features(name, info).astype(np.float64)), groups)
        ],
    )
