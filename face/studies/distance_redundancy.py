"""Vary reference redundancy while holding queries, gate and verification cutoffs fixed."""

import argparse
import csv
import hashlib
from pathlib import Path

import numpy as np

from .connectivity_eval import _write
from .path_audit import POOLS
from .routing import decision, support
from .routing_depth import scores
from .routing_replication import GATE, SEED, aggregate, matched_accept, read_data
from .score import read, require

METHODS = ("cosine", "centroid", "h2_sym", "h3_sym", "h3_static")
DEPTH_HASH = "92935eb5126bc708d787344dc7b7db32a07f831ad4567b4cc96d2f96efbb2076"
CACHE_HASH = "6d3d56044973d49607dbe60134f64f2849ed21760240702a1c937eca203d7619"
NEAR = 0.999


def collapse(reference):
    """Keep the first copy of each bit-identical vector, without identity labels."""
    rows = np.ascontiguousarray(reference)
    keys = rows.view(np.dtype((np.void, rows.dtype.itemsize * rows.shape[1])))
    _, keep = np.unique(keys, return_index=True)
    return rows[np.sort(keep)]


def near_copies(x):
    """One synthetic neighbor per source at a prescribed cosine in feature space."""
    z = x.astype(np.float64)
    z /= np.linalg.norm(z, axis=-1, keepdims=True)
    noise = np.random.default_rng(SEED + 1).standard_normal(z.shape)
    noise -= np.sum(noise * z, axis=-1, keepdims=True) * z
    noise /= np.linalg.norm(noise, axis=-1, keepdims=True)
    return NEAR * z + np.sqrt(1 - NEAR**2) * noise


def galleries(ref, jitter):
    """Return references in original order, preserving endpoint-independent tie breaks."""
    d = ref.shape[-1]
    four = ref[:, ::2].reshape(-1, d)
    repeated = np.repeat(four, 2, axis=0)
    unique = collapse(repeated)
    require(np.array_equal(unique, four), "Unexpected pre-existing duplicate")
    return {
        "eight": ref.reshape(-1, d),
        "four": four,
        "twice": repeated,
        "dedup": unique,
        "near": np.stack((four, jitter.reshape(-1, d)), axis=1).reshape(-1, d),
        "two_blocks": ref[:, :4].reshape(-1, d),
    }


def evaluate(query, ref, jitter, labels, thresholds):
    n = len(labels)
    diff = labels[:, None] != labels
    same = ~diff & ~np.eye(n, dtype=bool)

    def record(passes, values):
        routed = passes[:, None] & passes
        direct = values["cosine"] >= thresholds["cosine"]
        budget = int((direct & diff).sum())
        result = []
        for key in METHODS:
            fixed = decision(passes, values[key] >= thresholds[key], direct, same, diff, True)
            if key == "cosine":
                fixed["using_gallery_genuine"] = fixed["using_gallery_impostor"] = 0
                matched = direct
            else:
                matched = matched_accept(values[key], routed, direct, diff)
            fa = int((matched & diff).sum())
            require(fa <= budget, "Exceeded cosine budget")
            result.append(
                {
                    "method": key,
                    "passes": int(passes.sum()),
                    "endpoints": n,
                    **fixed,
                    "matched_true_accepts": int((matched & same).sum()),
                    "matched_false_accepts": fa,
                }
            )
        return result

    out = {}
    four_gate, four_scores = None, None
    pools = galleries(ref, jitter)
    for mode, gallery in pools.items():
        gate = support(query, gallery) >= GATE
        matrices = scores(query, gallery)[0]
        selected = {key: matrices[key] for key in METHODS}

        out[mode] = record(gate, selected)
        if mode == "four":
            four_gate, four_scores = gate, selected
        elif mode == "twice":
            # The second-best copy of a repeated maximum is itself a maximum.
            require(
                np.array_equal(gate, (query @ pools["four"].T).max(1) >= GATE), "Duplicate gate"
            )
            out["twice_gate"] = record(gate, four_scores)
            out["twice_score"] = record(four_gate, selected)
        elif mode == "dedup":
            require(out[mode] == out["four"], "Deduplicated counts changed")
            require(np.array_equal(gate, four_gate), "Deduplicated gate changed")
            for name in METHODS:
                require(
                    np.array_equal(selected[name], four_scores[name]), "Deduplicated scores changed"
                )
    return out


def measure(views, thresholds):
    labels = np.repeat(np.arange(80), 12)
    panels = np.random.default_rng(SEED).permutation(1600).reshape(10, 160)
    jitter = near_copies(views[:, 12::2])
    rows = {}
    for index, panel in enumerate(panels, 1):
        query = views[panel[:80], :12].reshape(-1, 512).astype(np.float64)
        for pool in POOLS:
            people = {
                "covered": panel[:80],
                "half": np.r_[panel[:40], panel[120:]],
                "external": panel[80:],
            }[pool]
            ref = views[people, 12:].astype(np.float64)
            conditions = evaluate(query, ref, jitter[people], labels, thresholds)
            for name, table in conditions.items():
                rows.setdefault(name, []).extend({"panel": index, "pool": pool, **r} for r in table)
        print(f"Verified duplicate controls on panel {index}/10", flush=True)
    return rows


def run(cache, cutoffs, depth, output):
    if output.exists():
        raise FileExistsError(output)
    views, original = read_data(cache, cutoffs)
    meta = read(cache / "metadata.json")
    require(meta["sha256"] == CACHE_HASH and meta["device"] == "cpu", "Expected frozen CPU cache")
    require(
        hashlib.sha256(depth.read_bytes().replace(b"\r\n", b"\n")).hexdigest() == DEPTH_HASH,
        "Changed depth calibration",
    )
    with depth.open(encoding="utf-8") as src:
        previous = {(r["pool"], r["method"]): r for r in csv.DictReader(src)}
    thresholds = {k: float(previous["covered", k]["threshold"]) for k in METHODS}
    require(
        all(thresholds[k] == original[k] for k in ("cosine", "centroid", "h3_sym")),
        "Inconsistent calibration",
    )
    rows = measure(views, thresholds)
    summaries = []
    for mode, table in rows.items():
        for row in aggregate(table, METHODS):
            name = row["method"]
            baseline = previous[row["pool"], name]
            for key, value in row.items():
                if mode == "eight" and key not in ("pool", "method"):
                    require(
                        value == float(baseline[key]), f"Original count changed for {name} {key}"
                    )
            summaries.append(
                {"condition": mode, **row, "gate": GATE, "threshold": thresholds[name]}
            )
    output.mkdir(parents=True)
    _write(output / "rates.csv", summaries)
    _write(
        output / "panels.csv",
        [{"condition": mode, **r} for mode, table in rows.items() for r in table],
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cache", type=Path, default=Path("runs/face-review-v1/routing_data"))
    parser.add_argument(
        "--cutoffs", type=Path, default=Path("face/reviews/intervention/paths/rates.csv")
    )
    parser.add_argument("--depth", type=Path, default=Path("face/reviews/routing/depth/rates.csv"))
    parser.add_argument("--output", type=Path, default=Path("face/reviews/distance/redundancy"))
    run(**vars(parser.parse_args()))
