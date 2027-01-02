"""Predict cross-light MUCT impostor rankings from the disjoint middle slot.

A0 uses all screened development owners with middle views. WCCN fits original
endpoint images only, at the pose study's fixed strength, and scores only
validation owners. Matched A0 and A0-to-WCCN probes use that same roster.
Top-k asks if the true highest-scoring *other* owner was nominated. Intervals
resample queries, keeping the gallery, seeds and fitted projections fixed.
"""

import argparse
from collections import defaultdict
from pathlib import Path

import numpy as np

from . import (
    channel_resplit,
    channel_transfer,
    confuser_predict,
    image_train,
    metric_head,
    metric_study,
    pose_overlap,
    pose_transfer,
)
from .channel_conditions import REPORT, row
from .quality_alignment import _unit


def _align(owners, fit, val):
    """Return dev positions and matching middle rows, fit first then validation."""
    dev = np.concatenate(channel_transfer.split("muct")[:2])
    if len(np.unique(owners)) != len(owners) or np.intersect1d(fit, val).size:
        raise ValueError("Expected unique middle rows and disjoint dev groups")
    ix = np.r_[fit, val]
    keep = ix[np.isin(dev[ix], owners)]
    positions = np.argsort(owners)
    middle = positions[np.searchsorted(owners[positions], dev[keep])]
    validation = np.isin(keep, val)
    if not np.array_equal(owners[middle], dev[keep]):
        raise ValueError("Middle row mismatch")
    return keep, middle, validation


def _inputs(runs, seed, fit, val):
    base = runs / "multiview/middle"
    middle = row(REPORT.parent / "pose/middle/audit.csv", seed=seed)
    layers = row(REPORT / "layers/audit.csv", panel="muct", seed=seed)
    files = {
        "owners": base / "owners.npy",
        "vectors": base / f"seed-{seed}.npy",
        "features": runs / f"quality/layers/muct-{seed}.npz",
    }
    if layers["checkpoint"] != middle["checkpoint"] or any(
        image_train.sha(path) != {**layers, **middle}[key]
        for key, path in files.items()
    ):
        raise ValueError("Unverified MUCT endpoint or middle cache")
    owners = np.load(files["owners"], allow_pickle=False)
    keep, mid, validation = _align(owners, fit, val)
    original = np.load(files["vectors"], allow_pickle=False, mmap_mode="r")[mid]
    if original.shape != (len(keep), 5, 512):
        raise ValueError("Expected five middle images per owner")
    z, _ = channel_resplit._development(runs, "muct", seed)
    train = z[fit, 0]
    ends = z[keep, 0].reshape(len(keep), 2, 5, -1)
    source = _unit(original)
    used = np.concatenate([train, z[keep[validation], 0]], axis=0).reshape(-1, 512)
    vectors = np.vstack((used, source.reshape(-1, 512)))
    if len(np.unique(vectors, axis=0)) != len(vectors):
        raise ValueError("Duplicate image features across source and endpoints")
    return train, ends, source, validation


def _panels(train, ends, middle, validation):
    yield "dev_a0", ends, middle
    ends, middle = ends[validation], middle[validation]
    yield "val_a0", ends, middle
    scatter = metric_head._unit_trace(metric_head._within(train))
    wccn = pose_transfer.head(scatter, train.mean((0, 1)), 100)
    target = _unit(wccn.encode(ends))
    yield "val_a0_to_wccn", target, middle
    yield "val_wccn", target, _unit(wccn.encode(middle))


def _sources(middle):
    center = _unit(middle.mean(1))
    centroid = pose_overlap._ranks(center, center)
    vector = _unit(center[:, None] + middle)
    for i, j in pose_overlap.PAIRS:
        q, g = middle[:, i], middle[:, j]
        yield (
            (i, j),
            {
                "centroid": centroid,
                "view": pose_overlap._ranks(q, g),
                "equal": confuser_predict._mixed_ranks(center, q, g, 0.5),
                "equal_vector": pose_overlap._ranks(vector[:, i], vector[:, j]),
            },
        )


def _rates(ends, middle):
    predictions = dict(_sources(middle))
    for slot, direction in enumerate(("first_to_last", "last_to_first")):
        for i, j in pose_overlap.PAIRS:
            truth = pose_overlap._ranks(ends[:, slot, i], ends[:, 1 - slot, j])
            stratum = "same" if i == j else "cross"
            others = dict(pose_overlap._controls(i, j))["disjoint"]
            for method, ranks in predictions[i, j].items():
                yield (
                    direction,
                    stratum,
                    method,
                    confuser_predict._query_hits(ranks, truth),
                )
                if method != "centroid":
                    control = np.mean(
                        [
                            confuser_predict._query_hits(predictions[p][method], truth)
                            for p in others
                        ],
                        axis=0,
                    )
                    yield direction, stratum, method + "_disjoint", control


def _summarize(group, hits):
    """Average camera pairs and directions within each seed before comparisons."""
    values = {
        method: np.stack([np.mean(rows[s], axis=0) for s in image_train.SEEDS])
        for method, rows in hits.items()
    }
    n = values["centroid"].shape[1]
    weights = (
        np.random.default_rng(207).multinomial(n, np.full(n, 1 / n), size=10000) / n
    )
    scores, effects = [], []
    for method, rates in values.items():
        scores.append(
            {
                **group,
                "source": method,
                "queries": n,
                "seeds": len(rates),
                "top1": rates[:, :, 0].mean(),
                "top5": rates[:, :, 1].mean(),
            }
        )
        if method == "equal_vector":
            continue
        delta = values["equal_vector"] - rates
        per_query = delta.mean(0)
        lower, upper = np.quantile(weights @ per_query, [0.025, 0.975], axis=0)
        for i, metric in enumerate(("top1", "top5")):
            effects.append(
                {
                    **group,
                    "method": "equal_vector",
                    "control": method,
                    "metric": metric,
                    "delta": per_query[:, i].mean(),
                    "lo": lower[i],
                    "hi": upper[i],
                    "positive_seeds": int((delta[:, :, i].mean(1) > 0).sum()),
                }
            )
    return scores, effects


def run(runs: Path, out: Path):
    if out.exists():
        raise FileExistsError(out)
    fit, val = confuser_predict._positions(runs)
    groups = defaultdict(lambda: defaultdict(lambda: defaultdict(list)))
    for seed in image_train.SEEDS:
        for panel, ends, middle in _panels(*_inputs(runs, seed, fit, val)):
            for direction, stratum, method, hits in _rates(ends, middle):
                for split in (direction, "both"):
                    groups[panel, split, stratum][method][seed].append(hits)
    summary, effects = [], []
    for (panel, split, stratum), group in groups.items():
        rates, paired = _summarize(
            {"panel": panel, "split": split, "stratum": stratum}, group
        )
        summary.extend(rates)
        effects.extend(paired)
    out.mkdir(parents=True)
    metric_study._save(out / "summary.csv", summary)
    metric_study._save(out / "effects.csv", effects)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--runs", type=Path, default=Path("runs"))
    parser.add_argument("--out", type=Path, required=True)
    run(**vars(parser.parse_args()))
