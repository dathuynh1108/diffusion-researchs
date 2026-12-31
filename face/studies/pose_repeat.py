"""Exploratory paired view resampling and CFP fold sensitivity. No model updates."""

import argparse
from collections import defaultdict
from pathlib import Path

import numpy as np

from . import pose_pairs as pairs_eval
from . import pose_templates as pooling
from .connectivity_eval import _write
from .pose_data import ROOT, SEED, features, load
from .score import require


def sample(groups, seed):
    rng = np.random.default_rng(seed)
    return [[(rng.permutation(f), rng.permutation(p)) for f, p in group] for group in groups]


def views(z, groups, repeats):
    for draw in range(1, repeats + 1):
        panels = pooling.matrices(z, sample(groups, SEED + draw))
        for row in pooling.summarize(pooling.decisions(panels)):
            yield {"draw": draw, **row}


def sensitivity(rows):
    groups = defaultdict(dict)
    for r in rows:
        group = groups[r["probe"], r["roster"], r["method"]]
        require(r["draw"] not in group, "Duplicate draw")
        group[r["draw"]] = r
    for (probe, roster, method), pairs in groups.items():
        base = groups.get((probe, "FFFF" if method == "mean" else roster, "mean"), {})
        require(pairs.keys() == base.keys(), "Missing draws")
        ref = "FFFF_mean" if method == "mean" else roster + "_mean"
        values = {
            "probe": probe,
            "roster": roster,
            "method": method,
            "baseline": ref,
            "draws": len(pairs),
        }
        for key in ("rank1", "tar", "far", "frozen_tar", "frozen_far"):
            raw = np.array([r[key] for r in pairs.values()])
            diff = raw - [base[k][key] for k in pairs]
            values.update(
                {
                    key: raw.mean(),
                    key + "_delta": diff.mean(),
                    key + "_min": diff.min(),
                    key + "_max": diff.max(),
                    key + "_wins": int((diff > 0).sum()),
                }
            )
        yield values


def arm_contrasts(records):
    # Paired folds, cluster the three seed differences in each fold.
    rows = []
    for variant in ("A6", "A7"):
        for protocol in pairs_eval.PROTOCOLS:
            for metric in ("accuracy", "far01_tar", "far01_far"):
                delta = []
                for seed in (42, 43, 44):

                    def array(arm, seed=seed, protocol=protocol, metric=metric):
                        return np.array(
                            [
                                r[metric]
                                for r in records[f"{arm}_{seed}"]
                                if r["protocol"] == protocol
                            ]
                        )

                    delta.append(array(variant) - array("A0"))
                delta = np.array(delta)
                means = delta.mean(1)
                pooled = delta.mean(0)
                idx = np.random.default_rng(SEED).integers(0, 10, size=(10000, 10))
                lo, hi = np.quantile(pooled[idx].mean(1), [0.025, 0.975])
                rows.append(
                    {
                        "arm": variant,
                        "protocol": protocol,
                        "metric": metric,
                        "seed42": means[0],
                        "seed43": means[1],
                        "seed44": means[2],
                        "mean": means.mean(),
                        "lo": lo,
                        "hi": hi,
                        "fold_wins": int((pooled > 1e-12).sum()),
                    }
                )
    return rows


def run(output):
    if output.exists():
        raise FileExistsError(output)
    info, pairs, y, groups = load()
    records = {}
    rows = []
    summary = []
    for name in info["models"]:
        z = pooling.unit(features(name, info).astype(np.float64))
        records[name] = pairs_eval.measure(z, pairs, y)
        if name in ("MBF", "A0_frozen"):
            draw = list(views(z, groups, 20))
            rows.extend({"model": name, **r} for r in draw)
            summary.extend({"model": name, **r} for r in sensitivity(draw))
    output.mkdir(parents=True)
    _write(output / "draws.csv", rows)
    _write(output / "summary.csv", summary)
    _write(output / "arms.csv", arm_contrasts(records))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=ROOT / "repeats")
    run(**vars(parser.parse_args()))
