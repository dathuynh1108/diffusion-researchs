"""Run a second copy of the direct cosine through the E5 alternative ROC rule."""

import argparse
import csv
from pathlib import Path

import numpy as np

from .connectivity_eval import _write
from .distance_real import POOLS, data
from .distance_study import NEG, POS, SEED, counts, galleries, read_data
from .routing import support
from .score import read, require

EVIDENCE = Path(__file__).resolve().parents[1] / "reviews" / "distance"


def compare(pos, neg, cutoff, rp, rn):
    """Only the ROC convention changes. Fallback retains direct decisions."""
    dp, dn = pos >= cutoff, neg >= cutoff
    other = counts(pos, neg, cutoff, dp, dn, rp, rn)
    ta, fa = int(dp.sum()), int(dn.sum())
    for prefix in ("", "gate_"):
        require(other[prefix + "matched_false_accepts"] == fa, "Cosine budget mismatch")
        require(other[prefix + "matched_true_accepts"] >= ta, "Lost a direct acceptance")
    return {
        "genuine": len(pos),
        "impostor": len(neg),
        "eligible_genuine": int(rp.sum()),
        "eligible_impostor": int(rn.sum()),
        "eligible_budget": int((rn & dn).sum()),
        "direct_ta": ta,
        "direct_fa": fa,
        "raw_ta": other["matched_true_accepts"],
        "raw_fa": other["matched_false_accepts"],
        "gated_ta": other["gate_matched_true_accepts"],
        "gated_fa": other["gate_matched_false_accepts"],
    }


def gains(row):
    row = row.copy()
    for name in ("raw", "gated"):
        diff = row[name + "_ta"] - row["direct_ta"]
        row[name + "_extra_ta"] = diff
        row[name + "_gain_pp"] = 100 * diff / row["genuine"]
    return row


def measure(dataset, views, cutoff, gate, evidence, pools=None):
    with (evidence / "panels.csv").open(encoding="utf-8") as f:
        prior = {
            (int(row["panel"]), row["pool"]): row
            for row in csv.DictReader(f)
            if row["method"] == "cosine"
        }
    panels = np.random.default_rng(SEED).permutation(1600).reshape(10, 160)
    rows = []
    for i, ids in enumerate(panels, 1):
        q = views[ids[:80], :12].reshape(-1, 512).astype(np.float64)
        cosine = q @ q.T
        pos, neg = cosine[POS], cosine[NEG]
        for pool, ref in galleries(views, ids):
            if pools is not None and pool not in pools:
                continue
            passed = support(q, ref) >= gate
            route = passed[:, None] & passed[None, :]
            row = compare(pos, neg, cutoff, route[POS], route[NEG])
            row["passes"] = int(passed.sum())
            old = prior.pop((i, pool))
            for key in (
                "passes",
                "genuine",
                "impostor",
                "eligible_genuine",
                "eligible_impostor",
            ):
                require(row[key] == int(old[key]), f"Changed panel or routing for {key}")
            require(
                row["direct_ta"] == int(old["true_accepts"]),
                "Changed direct true accepts",
            )
            require(row["direct_fa"] == int(old["false_accepts"]), "Changed direct budget")
            rows.append({"dataset": dataset, "pool": pool, "panel": i, **row})
    require(not prior, "Missing cosine panels")
    return rows


def summary(rows):
    for source, pool in dict.fromkeys((r["dataset"], r["pool"]) for r in rows):
        group = [r for r in rows if (r["dataset"], r["pool"]) == (source, pool)]
        require([r["panel"] for r in group] == list(range(1, 11)), "Incomplete panel series")
        totals = {
            k: sum(r[k] for r in group) for k in group[0] if k not in ("dataset", "pool", "panel")
        }
        yield gains({"dataset": source, "pool": pool, **totals})


def run(synthetic, real, output):
    grid = EVIDENCE / "grid"
    ms = EVIDENCE / "real"
    config = read(grid / "metadata.json")
    metadata = read(ms / "metadata.json")
    require(config["panel_seed"] == metadata["panel_seed"] == SEED, "Panel seed mismatch")
    views, original = read_data(synthetic, EVIDENCE.parent / "intervention" / "paths" / "rates.csv")
    require(
        config["part5_sha256"] == read(synthetic / "metadata.json")["sha256"],
        "Changed cache",
    )
    require(config["thresholds"]["cosine"] == original["cosine"], "Changed cutoff")
    rows = measure("digiface", views, original["cosine"], config["gate"], grid)
    del views
    _, evaluation, meta = data(real)
    require(metadata["extraction"]["sha256"] == meta["sha256"], "Changed MS1MV2 cache")
    with (ms / "calibration.csv").open(encoding="utf-8") as f:
        [cutoff] = [float(r["threshold"]) for r in csv.DictReader(f) if r["method"] == "cosine"]
    rows.extend(measure("ms1mv2", evaluation, cutoff, metadata["gate"], ms, POOLS))
    totals = list(summary(rows))
    output.mkdir(parents=True, exist_ok=True)
    _write(output / "panels.csv", [gains(r) for r in rows])
    _write(output / "summary.csv", totals)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--synthetic", type=Path, default=Path("runs/face-review-v1/routing_data"))
    p.add_argument("--real", type=Path, default=Path("runs/face-distance-v1/real_data"))
    p.add_argument("--output", type=Path, default=EVIDENCE.parent / "manifold" / "headroom")
    run(**vars(p.parse_args()))
