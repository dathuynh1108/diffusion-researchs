"""Test signed view differences with identities held out for calibration and scoring."""

import argparse
from pathlib import Path

import numpy as np

from ..artifacts import write_json
from .connectivity_eval import _write
from .motion_bootstrap import intervals
from .motion_templates import (
    alternate_directions,
    coverage,
    cross,
    extremes,
    load,
    templates,
)
from .pose_ties import shortlist
from .score import require

FAR = 0.001
GRID = (0.0, 0.01, 0.025, 0.05, 0.1, 0.2, 0.4)
SPLITS = {"fit": slice(500), "cal": slice(500, 1000), "test": slice(1000, None)}


def cutoff(scores, far=FAR):
    n = len(scores)
    require(n > 1 and scores.shape == (n, n) and np.isfinite(scores).all(), "Bad scores")
    require(0 <= far < 1, "Invalid budget")
    cost = -scores[~np.eye(n, dtype=bool)]
    k = int(far * len(cost))
    return -np.partition(cost, k)[k]


def fit_weight(mean, change):
    rows = []
    for weight in GRID:
        score = mean + weight * change
        cut = cutoff(score)
        hits = int((score.diagonal() > cut).sum())
        rows.append({"weight": weight, "ta": hits, "fa": int((score > cut).sum()) - hits})
    return max(rows, key=lambda row: row["ta"])["weight"], rows


def identification(score, base):
    n = len(score)
    ids = np.arange(n)
    wins, ref, tied, mean_hits, gains, losses = [], [], [], [], [], []
    for s, b in [(score, base), (score.T, base.T)]:
        wins.append(s.argmax(1) == ids)
        ref.append(b.argmax(1) == ids)
        i, left, right = shortlist(b)
        chosen = np.where(s[i, right] > s[i, left], right, left)
        tied.extend(i)
        mean_hits.extend(i == left)
        gains.extend((i != left) & (i == chosen))
        losses.extend((i == left) & (i != chosen))
    correct, original = np.stack(wins), np.stack(ref)
    return {
        "queries": n * 2,
        "hits": int(correct.sum()),
        "gains": int((correct & ~original).sum()),
        "losses": int((~correct & original).sum()),
        "close": len(tied),
        "close_labels": len(set(tied)),
        "close_mean_hits": sum(mean_hits),
        "close_gain": sum(gains),
        "close_loss": sum(losses),
    }


def verification(score, base, cut, ref_cut):
    n = len(score)
    accepted, previous = score > cut, base > ref_cut
    hits, old = accepted.diagonal(), previous.diagonal()
    fa = int(accepted.sum() - hits.sum())
    fixed, broken = (hits & ~old).sum(), (old & ~hits).sum()
    return {
        "cut": cut,
        "genuine": n,
        "impostors": n * (n - 1),
        "ta": int(hits.sum()),
        "fa": fa,
        "tar": hits.mean(),
        "far": fa / (n * (n - 1)),
        "fixed": int(fixed),
        "broken": int(broken),
        "added_fa": int((accepted & ~previous).sum() - fixed),
        "removed_fa": int((~accepted & previous).sum() - broken),
    }


def score_panel(t, fit, weights, seed):
    mean = cross(t.center)
    change = cross(t.direction)
    yield "mean", mean
    yield "selected", mean + weights["signed"] * change
    yield "order_free", mean + weights["order_free"] * abs(change)
    yield "aligned", (cross(t.endpoints[:, :, 0]) + cross(t.endpoints[:, :, 1])) / 2
    yield "all_eight", cross(t.pooled)
    yield "reversed_010", mean - 0.1 * change
    for name, d in alternate_directions(t, fit, seed):
        yield name + "_only", d
        yield name + "_010", mean + 0.1 * d


def evaluate(data, model, results):
    fit, cal, test = data
    mean, delta = cross(fit.center), cross(fit.direction)
    weights = {}
    for variant, d in [("signed", delta), ("order_free", abs(delta))]:
        weight, grid = fit_weight(mean, d)
        weights[variant] = weight
        results["fit"].extend(
            {"model": model, "variant": variant, "selected": r["weight"] == weight, **r}
            for r in grid
        )
    base_cal, base = cross(cal.center), cross(test.center)
    ref_cut, ref_roc = cutoff(base_cal), cutoff(base)
    has_sides = ((test.geometry[:, :, 0, 1] <= -0.05) & (test.geometry[:, :, 1, 1] >= 0.05)).all(1)
    for (key, c), (method, s) in zip(
        score_panel(cal, fit, weights, 60), score_panel(test, fit, weights, 61), strict=True
    ):
        require(key == method, "Mismatched methods")
        tags = {"model": model, "method": method}
        cut = cutoff(c)
        results["verification"].append({**tags, **verification(s, base, cut, ref_cut)})
        results["roc"].append({**tags, **verification(s, base, cutoff(s), ref_roc)})
        results["identification"].append({**tags, **identification(s, base)})
        if method in {"selected", "order_free", "signed_010", "residual_010", "all_eight"}:
            results["uncertainty"].append({**tags, **intervals(base_cal, c, base, s, far=FAR)})
        for group, mask in [
            ("all", np.ones(len(s), dtype=bool)),
            ("both_sides", has_sides),
            ("other", ~has_sides),
        ]:
            n = int(mask.sum())
            if n < 2:
                continue
            ix = np.ix_(mask, mask)
            subset = s[ix]
            results["support"].append(
                {
                    **tags,
                    "group": group,
                    "same": subset.diagonal().mean(),
                    "different": (subset.sum() - subset.trace()) / (n * (n - 1)),
                    **verification(subset, base[ix], cut, ref_cut),
                }
            )
    print(model, "selected weights", weights, flush=True)


def run(output):
    if output.exists():
        raise FileExistsError(output)
    meta, geometry, encoders = load()
    keep, idx = extremes(geometry)
    splits = {
        name: coverage(geometry[part], idx[part], keep[part]) for name, part in SPLITS.items()
    }
    tables = {
        k: [] for k in ("fit", "verification", "roc", "identification", "uncertainty", "support")
    }
    for model, x in encoders.items():
        data = [templates(x[s], geometry[s], idx[s], keep[s]) for s in SPLITS.values()]
        evaluate(data, model, tables)
    output.mkdir(parents=True)
    write_json(output / "panel.json", {"source": meta, "support": splits})
    for table, rows in tables.items():
        _write(output / (table + ".csv"), rows)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--output", type=Path, default=Path("runs/face-motion-v1/scores"))
    run(**vars(p.parse_args()))
