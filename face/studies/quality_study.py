"""Paired DigiFace verification of the locked loss and exposure contrasts."""

import argparse
import csv
from pathlib import Path

import numpy as np

from ..reviews.teacher_study.analysis.compact_head import CompactHead
from . import (
    balanced_scores,
    balanced_study,
    image_train,
    image_verify,
    metric_study,
    quality_audit,
)

RNG = {"fresh": 7851, "balanced": 7845, "part5": 7847}
METHODS = (
    "raw",
    "graph",
    "both",
    "direct",
    "seen",
    "new_pos",
    "new_neg",
    "pos",
    "neg",
    "uniform",
    "arc",
)


def panel_data(runs, panel, seed):
    original = runs / "graph_full"
    if panel not in ("fresh", "confirm"):
        return balanced_study._panel(original, runs / "multiview", seed, panel)
    source = runs / "quality" / panel
    path = source / f"seed-{seed}.npz"
    with (source / "audit.csv").open() as f:
        (row,) = (r for r in csv.DictReader(f) if int(r["seed"]) == seed)
    if row["vectors"] != image_train.sha(path) or row["checkpoint"] != image_train.sha(
        original / "results" / f"seed-{seed}" / "A0" / "final.pt"
    ):
        raise ValueError("Unexpected fresh panel provenance")
    return metric_study._load(path, (2000, 2000, 5))


def head(runs, seed, method):
    models = runs / "quality" / "models"
    with (models / "heads.csv").open() as f:
        (row,) = (
            r
            for r in csv.DictReader(f)
            if int(r["seed"]) == seed and r["method"] == method
        )
    path = models / f"seed-{seed}" / f"{method}.npz"
    if row["sha256"] != image_train.sha(path):
        raise ValueError("Head mismatch")
    return CompactHead.load(path)


def measure(val, test, draws, *, scale=1):
    """Use transferred validation cuts for point rates. Bootstrap only test log-TAR.

    For non-unit inner products, scale both splits equally so the unit-cosine
    kernel never clips any scores. Restore the original threshold units.
    """
    v, t = draws
    if scale != 1:
        if not all(
            np.isfinite(z).all() and np.linalg.norm(z, axis=-1).max() < scale
            for z in (val, test)
        ):
            raise ValueError("Cannot guarantee unclipped scores")
        val, test = val / scale, test / scale
    else:
        val, test = (image_verify._panel(z, z.shape[1]) for z in (val, test))
    cuts = image_verify._measure(val, v[:1])
    scores = image_verify._measure(test, t, np.broadcast_to(cuts, (len(t), 2)))
    point = {
        k: float(x[0]) * (scale**2 if k.startswith("threshold") else 1)
        for k, x in scores.items()
    }
    return point, scores["log_tar"]


def contrast(name, delta, band=None):
    lo, hi = np.quantile(delta[1:], [0.025, 0.975])
    return {
        "comparison": name,
        "delta": delta[0],
        "lo": lo,
        "hi": hi,
        "sim_lo": "" if band is None else delta[0] - band,
        "sim_hi": "" if band is None else delta[0] + band,
    }


def effects(scores):
    comparisons = {
        f"both-{k}": scores["both"] - v for k, v in scores.items() if k != "both"
    }
    comparisons["graph-raw"] = scores["graph"] - scores["raw"]
    source = scores["both"] - scores["seen"]
    swap = scores["new_pos"] - scores["new_neg"]
    comparisons.update(source_pos=(source + swap) / 2, source_neg=(source - swap) / 2)
    width = balanced_scores.radius(
        np.stack([comparisons[k].mean(0) for k in ("source_pos", "source_neg")])
    )
    for name, delta in comparisons.items():
        row = contrast(
            name, delta.mean(0), width if name.startswith("source_") else None
        )
        yield {**row, "positive": int((delta[:, 0] > 0).sum())}


def run(runs, panel, out):
    rows, audit = [], []
    scores = {k: [] for k in METHODS}
    for seed in image_train.SEEDS:
        x, y = panel_data(runs, panel, seed)
        draws = image_verify._draws(len(x), len(y), 1000, RNG[panel], x.shape[1])
        keep = {"raw": y}
        for k in METHODS:
            a, b = x, y
            if k != "raw":
                h = head(runs, seed, k)
                a, b = h.encode(x), h.encode(y)
            if k in ("graph", "both"):
                keep[k] = b
            point, area = measure(a, b, draws)
            scores[k].append(area)
            rows.append(dict(seed=seed, method=k, **point))
            print(panel, seed, k, area[0], flush=True)
        for ref in ("raw", "graph"):
            audit.append(
                dict(
                    seed=seed,
                    reference=ref,
                    **quality_audit.compare(keep[ref], keep["both"]),
                )
            )
    out.mkdir(parents=True, exist_ok=True)
    metric_study._save(out / "scores.csv", rows)
    metric_study._save(out / "audit.csv", audit)
    metric_study._save(
        out / "effects.csv", list(effects({k: np.stack(v) for k, v in scores.items()}))
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--panel", choices=RNG, required=True)
    for k in ("runs", "out"):
        parser.add_argument("--" + k, type=Path, required=True)
    run(**vars(parser.parse_args()))
