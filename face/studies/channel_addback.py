"""Development-only add-back checks at fixed strengths and a fixed 10% weight.

The screen uses external features across labels. Fit and score only the surviving
development rows. Overlapping resplits measure sensitivity, not independent trials.
"""

import argparse
from enum import StrEnum
from pathlib import Path

import numpy as np

from . import channel_resplit, image_train, metric_study
from . import channel_transfer as ct
from .channel_screen import screen
from .quality_alignment import _unit

STRENGTHS = {"muct": (100, 100), "fei": (10, 30)}  # matched, channel
WEIGHT = 0.1


class Method(StrEnum):
    MATCHED = "matched"
    CHANNEL = "channel"
    VECTOR_ADDBACK = "vector_addback"
    PREDICTION_MIX = "prediction_mix"
    MATCHED_MIX = "matched_mix"


def _splits(panel, parts):
    """Keep the original development positions and assignments after screening."""
    dev = np.concatenate(ct.split(panel)[:2])
    keep = np.isin(dev, np.concatenate(parts[:2]))
    for split, train, val in channel_resplit._splits(panel):
        yield split, train[keep[train]], val[keep[val]]


def _scores(panel, z, u, train, val):
    matched_strength, channel_strength = STRENGTHS[panel]
    fit_z, fit_u = z[train], u[train]
    matched = ct.fit(fit_z, fit_u, Method.MATCHED)
    channel = ct.fit(fit_z, fit_u, Method.CHANNEL)
    vz, vu = z[val, 0], u[val, 0]
    prediction = (vu - channel.mu_u) @ channel.B
    residual = channel.residual(vz, vu)
    whitening = channel.matrix(channel_strength)
    mask = ct.layout(panel, None)[2]
    baseline = ct.pairs(matched.encode(vz, vu, matched_strength), mask)
    current = ct.pairs(_unit(residual @ whitening), mask)
    restored = _unit((residual + WEIGHT * prediction) @ whitening)
    predicted = ct.pairs(_unit(prediction), mask)
    return {
        Method.MATCHED: baseline,
        Method.CHANNEL: current,
        Method.VECTOR_ADDBACK: ct.pairs(restored, mask),
        Method.PREDICTION_MIX: (1 - WEIGHT) * current + WEIGHT * predicted,
        Method.MATCHED_MIX: (1 - WEIGHT) * current + WEIGHT * baseline,
    }


def _aggregate(panel, points):
    """Pair by seed, then give each split equal weight regardless of its size."""
    by_key = {(r["split"], r["seed"], r["method"]): r["log_tar"] for r in points}
    splits = range(1, channel_resplit.REPEATS + 1)
    seeds = image_train.SEEDS
    expected = {(i, s, m) for i in splits for s in seeds for m in Method}
    if len(by_key) != len(points) or by_key.keys() != expected:
        raise ValueError("Expected one observation per split, seed and method")
    effects, summary = [], []
    for method in Method:
        means, deltas = [], []
        for split in splits:
            values = np.array([by_key[split, seed, method] for seed in seeds])
            channel = [by_key[split, seed, Method.CHANNEL] for seed in seeds]
            means.append(values.mean())
            deltas.append((values - channel).mean())
            effects.append(
                {
                    "panel": panel,
                    "split": split,
                    "method": method,
                    "log_tar": means[-1],
                    "delta": deltas[-1],
                }
            )
        summary.append(
            {
                "panel": panel,
                "method": method,
                "splits": len(splits),
                "log_tar": np.mean(means),
                "mean_delta": np.mean(deltas),
                "median_delta": np.median(deltas),
                "wins": int(np.count_nonzero(np.array(deltas) > 0)),
            }
        )
    return effects, summary


def run(runs: Path, out: Path):
    if out.exists():
        raise FileExistsError(out)
    points, effects, summary = [], [], []
    for panel in STRENGTHS:
        parts, _ = screen(runs, panel)
        splits = list(_splits(panel, parts))
        rows = []
        for seed in image_train.SEEDS:
            z, u = channel_resplit._development(runs, panel, seed)
            for split, train, val in splits:
                scores = _scores(panel, z, u, train, val)
                for method, pairs in scores.items():
                    rows.append(
                        {
                            "panel": panel,
                            "split": split,
                            "fit": len(train),
                            "validation": len(val),
                            "seed": seed,
                            "method": method,
                            "log_tar": ct.calibrate(pairs)[0],
                        }
                    )
            print(panel, seed, flush=True)
        per_split, overall = _aggregate(panel, rows)
        points.extend(rows)
        effects.extend(per_split)
        summary.extend(overall)
    out.mkdir(parents=True)
    metric_study._save(out / "points.csv", points)
    metric_study._save(out / "effects.csv", effects)
    metric_study._save(out / "summary.csv", summary)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--runs", type=Path, default=Path("runs"))
    parser.add_argument("--out", type=Path, required=True)
    run(**vars(parser.parse_args()))
