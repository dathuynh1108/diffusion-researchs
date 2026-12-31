"""Post-hoc paired verification under reference replacement on two frozen cohorts."""

import argparse
import csv
from pathlib import Path

import numpy as np

from .connectivity import edges
from .connectivity_eval import _write
from .diffusion_distance import _gram, _negative_distance
from .distance_real import data
from .distance_study import SEED, read_data
from .path_audit import basis, unit
from .routing import support
from .score import read, require

METHODS = ("cosine", "centroid", "h2_sym", "sym_a0", "h3_a1", "dd2_a0", "dd2_a1")


def scores(query, reference, k=30):
    """Same full-state calculations as distance_study, skipping unused depths."""
    w, g, _ = edges(query, reference, k)
    b, _ = basis(w, g, True)
    d = w.sum(1)
    r = g.sum(1) + w.sum(0)
    center = w @ reference
    values = {
        "cosine": query @ query.T,
        "centroid": unit(center @ center.T),
        "h2_sym": (b @ b.T) * np.sqrt(np.outer(d, d)),
    }
    for alpha in (0, 1):
        links = w if not alpha else w * np.outer(d**-1.0, r**-1.0)
        graph = g if not alpha else g * np.outer(r**-1.0, r**-1.0)
        dq = links.sum(1)
        dr = graph.sum(1) + links.sum(0)
        volume = dq.sum() + dr.sum()
        a = links / dq[:, None]
        back = links.T / dr[:, None]
        q2 = a @ back
        r2 = a @ (graph / dr[:, None])
        h3 = r2 @ back
        if alpha:
            values["h3_a1"] = h3
        else:
            values["sym_a0"] = np.sqrt(h3 * h3.T)
        values[f"dd2_a{alpha}"] = _negative_distance(
            _gram(q2, dq / volume) + _gram(r2, dr / volume)
        )
    return values


def galleries(ids):
    require(len(np.unique(ids)) == len(ids) == 160, "Invalid panel")
    return {
        "half": np.r_[ids[:40], ids[120:]],
        "opposite": np.r_[ids[40:80], ids[120:]],
        "placebo": np.r_[ids[:40], ids[80:120]],
    }


def decisions(values, passed, thresholds, n):
    """Restrict only the evaluation pairs, after building the full graph."""
    route = passed[:n, None] & passed[None, :n]
    direct = values["cosine"][:n, :n] >= thresholds["cosine"]
    result = {}
    for name in METHODS:
        require(np.isfinite(values[name]).all(), "Invalid score")
        raw = values[name][:n, :n] >= thresholds[name]
        result[name, "raw"] = raw
        result[name, "gated"] = np.where(route, raw, direct)
    return result


def transitions(before, after, labels):
    same = labels[:, None] == labels
    counts = {}
    for name, mask in (("genuine", same & ~np.eye(len(labels), dtype=bool)), ("impostor", ~same)):
        a, b = before[mask], after[mask]
        counts[name] = len(a)
        counts[name + "_kept_accept"] = int((a & b).sum())
        counts[name + "_kept_reject"] = int((~a & ~b).sum())
        counts[name + "_lost"] = int((a & ~b).sum())
        counts[name + "_gained"] = int((~a & b).sum())
    return counts


def metrics(counts):
    out = dict(counts)
    for name, rate in (("genuine", "tar"), ("impostor", "far")):
        total = counts[name]
        kept = counts[name + "_kept_accept"]
        lost = counts[name + "_lost"]
        gained = counts[name + "_gained"]
        out[name + "_unchanged"] = kept + counts[name + "_kept_reject"]
        require(out[name + "_unchanged"] + lost + gained == total, "Unaccounted decision")
        out[name + "_before"] = kept + lost
        out[name + "_after"] = kept + gained
        out[name + "_net"] = gained - lost
        out[name + "_flip_rate"] = (lost + gained) / total
        out[rate + "_before"] = (kept + lost) / total
        out[rate + "_after"] = (kept + gained) / total
        out[rate + "_delta"] = (gained - lost) / total
    return out


def evaluate(dataset, views, thresholds, gate):
    panels = np.random.default_rng(SEED).permutation(1600).reshape(10, 160)
    labels = np.repeat(np.arange(40), 12)
    rows, totals = [], {}
    for panel, ids in enumerate(panels, 1):
        query = views[ids[:80], :12].reshape(-1, 512).astype(np.float64)
        for gallery, selection in galleries(ids).items():
            refs = views[selection, 12:].reshape(-1, 512).astype(np.float64)
            passed = support(query, refs) >= gate
            current = decisions(scores(query, refs), passed, thresholds, len(labels))
            if gallery == "half":
                baseline = current
                continue
            for (name, mode), before in baseline.items():
                after = current[name, mode]
                if name == "cosine":
                    require(np.array_equal(before, after), "Direct decision changed")
                key = (gallery, name, mode)
                fields = {"dataset": dataset, "replacement": gallery, "method": name, "mode": mode}
                counts = transitions(before, after, labels)
                rows.append({**fields, "panel": panel, **metrics(counts)})
                if key not in totals:
                    totals[key] = (fields, dict.fromkeys(counts, 0))
                for k, v in counts.items():
                    totals[key][1][k] += v
        print(f"{dataset} panel {panel}/10", flush=True)
    return rows, [{**fields, **metrics(counts)} for fields, counts in totals.values()]


def run(output):
    for name in ("panels.csv", "summary.csv"):
        if (output / name).exists():
            raise FileExistsError(output / name)
    root = Path("runs/face-distance-v1")
    cache = Path("runs/face-review-v1/routing_data")
    views, _ = read_data(cache, Path("face/reviews/intervention/paths/rates.csv"))
    grid = read(Path("face/reviews/distance/grid/metadata.json"))
    require(grid["panel_seed"] == SEED, "Different panel seed")
    require(grid["part5_sha256"] == read(cache / "metadata.json")["sha256"], "Changed cache")
    rows, summary = evaluate("digiface", views, grid["thresholds"], grid["gate"])
    del views
    real = read(root / "real/metadata.json")
    _, views, meta = data(root / "real_data")
    require(real["panel_seed"] == SEED, "Different real panel seed")
    require(real["extraction"]["sha256"] == meta["sha256"], "Changed real cache")
    with (root / "real/calibration.csv").open(encoding="utf-8") as stream:
        cutoffs = {r["method"]: float(r["threshold"]) for r in csv.DictReader(stream)}
    panels, totals = evaluate("ms1mv2", views, cutoffs, real["gate"])
    output.mkdir(parents=True, exist_ok=True)
    _write(output / "panels.csv", rows + panels)
    _write(output / "summary.csv", summary + totals)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=Path("face/reviews/distance/decisions"))
    run(**vars(parser.parse_args()))
