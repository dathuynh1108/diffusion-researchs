"""Route a pair to gallery verification only with evidence for both endpoints."""

import argparse
import csv
from collections import Counter
from pathlib import Path

import numpy as np

from .connectivity_eval import PANEL_SEED, _write, load
from .connectivity_rates import CALIBRATION, PANELS
from .connectivity_swap import rotate
from .path_audit import POOLS, scores
from .score import require

METHODS = ("cosine", "centroid", "h3", "h3_sym", "h3_flat", "h4_unit")


def support(query, reference):
    # Use a second view to avoid a single close reference deciding eligibility.
    return np.partition(query @ reference.T, -2, axis=1)[:, -2]


def cutoff(negative):
    if negative.ndim != 1 or not len(negative) or not np.isfinite(negative).all():
        raise ValueError("Expected finite scores from unrelated references")
    rank = len(negative) // 100
    boundary = -np.partition(-negative, rank)[rank]
    return float(np.nextafter(boundary, np.inf))


def decision(eligible, gallery, direct, genuine, impostor, routed):
    use = eligible[:, None] & eligible[None, :] if routed else np.ones_like(direct)
    accept = np.where(use, gallery, direct)
    out = Counter()
    for kind, mask in (("genuine", genuine), ("impostor", impostor)):
        out[kind] = int(mask.sum())
        out["using_gallery_" + kind] = int((use & mask).sum())
        out["accepted_" + kind] = int((accept & mask).sum())
        out["extra_" + kind] = int((accept & ~direct & mask).sum())
        out["lost_" + kind] = int((direct & ~accept & mask).sum())
    return out


def run(root, cutoffs, output):
    if output.exists():
        raise FileExistsError(output)
    _, (views, external) = load(root)
    rng = np.random.default_rng(PANEL_SEED)
    panels, donors = [rng.permutation(2000).reshape(PANELS, 80) for _ in range(2)]
    with cutoffs.open(encoding="utf-8") as f:
        thresholds = {
            r["method"]: float(r["threshold"]) for r in csv.DictReader(f) if r["pool"] == "covered"
        }
    require(all(m in thresholds for m in METHODS), "Incomplete thresholds")
    labels = np.repeat(np.arange(80), 12)
    diff = labels[:, None] != labels
    same = ~diff & ~np.eye(len(labels), dtype=bool)

    def flat(x):
        return x.reshape(-1, 512).astype(np.float64)

    negatives = np.concatenate(
        [
            support(flat(views[q, :12]), flat(external[r]))
            for q, r in zip(panels[:CALIBRATION], donors[:CALIBRATION], strict=True)
        ]
    )
    gate = cutoff(negatives)
    rows = []
    for pool in POOLS:
        totals = {
            (m, route): Counter()
            for m in METHODS
            for route in ((False,) if m == "cosine" else (False, True))
        }
        passes = observed = 0
        for i in range(CALIBRATION, PANELS):
            people, other = panels[i], rotate(panels)[i]
            q = flat(views[people, :12])
            gallery = flat(
                {
                    "covered": views[people, 12:],
                    "external": external[donors[i]],
                    "half": views[np.r_[people[:40], other[40:]], 12:],
                }[pool]
            )
            eligible = support(q, gallery) >= gate
            observed += len(q)
            passes += int(eligible.sum())
            values, _ = scores(q, gallery)
            direct = values["cosine"] >= thresholds["cosine"]
            for (m, route), count in totals.items():
                count.update(
                    decision(eligible, values[m] >= thresholds[m], direct, same, diff, route)
                )
        for (m, route), count in totals.items():
            if m == "cosine":
                count["using_gallery_genuine"] = count["using_gallery_impostor"] = 0
            rows.append(
                {
                    "pool": pool,
                    "method": m,
                    "routed": route,
                    "gate": gate,
                    "threshold": thresholds[m],
                    "calibration_passes": int((negatives >= gate).sum()),
                    "calibration_size": len(negatives),
                    "passes": passes,
                    "endpoints": observed,
                    **count,
                    "tar": count["accepted_genuine"] / count["genuine"],
                    "far": count["accepted_impostor"] / count["impostor"],
                }
            )
    output.parent.mkdir(parents=True, exist_ok=True)
    _write(output, rows)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root", type=Path, default=Path("runs/face-connectivity-v1"))
    p.add_argument("--cutoffs", type=Path, default=Path("runs/face-review-v1/paths/rates.csv"))
    p.add_argument("--output", type=Path, default=Path("runs/face-review-v1/routing.csv"))
    run(**vars(p.parse_args()))


if __name__ == "__main__":
    main()
