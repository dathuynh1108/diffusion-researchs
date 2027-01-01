"""Ten post hoc development resplits at fixed, method-matched strengths.

Use only the primary development pool. Each contrast pairs methods, seeds and
owners. Repeated splits overlap, so their spread describes sensitivity to the
partition and cannot be interpreted as a sampling confidence interval.
"""

import argparse
from collections import defaultdict
from pathlib import Path

import numpy as np

from . import channel_transfer, image_train, metric_study
from .quality_alignment import _unit

STRENGTHS = {"muct": (100,), "fei": (10, 30)}
RNG = {"muct": 8104, "fei": 8105}
REPEATS = 10


def _development(runs, panel, seed):
    train, val, _ = channel_transfer.split(panel)
    dev = np.concatenate((train, val))
    # The archive stores all people together. Slice before any computations.
    with np.load(
        runs / f"quality/layers/{panel}-{seed}.npz", allow_pickle=False
    ) as src:
        z, u = src["z"][dev], src["u11"][dev]
    if (
        z.shape != (len(dev), 3, 10, 512)
        or u.shape != z.shape
        or not np.isfinite(u).all()
    ):
        raise ValueError(
            "Expected paired original, flipped and cropped development features"
        )
    if not np.allclose(np.linalg.norm(z, axis=-1), 1, rtol=0, atol=1e-6):
        raise ValueError("Expected unit embeddings")
    return _unit(z), u.astype(float)


def _splits(panel):
    """Positions in the development pool, shared by all seeds and both methods."""
    train, val, _ = channel_transfer.split(panel)
    rng = np.random.default_rng(RNG[panel])
    for split in range(1, REPEATS + 1):
        ix = rng.permutation(len(train) + len(val))
        yield split, ix[: len(train)], ix[len(train) :]


def _rates(vectors):
    scores = channel_transfer.pairs(vectors, np.ones((5, 5), bool))
    area, cut, _ = channel_transfer.calibrate(scores)
    ids = np.arange(len(scores))
    positives = scores[ids, ids]
    tp = int((positives > cut).sum())
    return {"log_tar": area, "roc": tp / positives.size, "roc_tp": tp}


def _evaluate(panel, seed, z, u):
    for split, train, val in _splits(panel):
        n = len(val)
        for method in channel_transfer.PRIMARY:
            model = channel_transfer.fit(z[train], u[train], method)
            for strength in STRENGTHS[panel]:
                vectors = model.encode(z[val, 0], u[val, 0], strength)
                yield {
                    "panel": panel,
                    "split": split,
                    "strength": strength,
                    "seed": seed,
                    "method": method,
                    "genuine": 25 * n,
                    "impostors": 25 * n * (n - 1),
                    **_rates(vectors),
                }


def _effects(points):
    groups = defaultdict(list)
    for row in points:
        groups[row["panel"], row["strength"], row["split"]].append(row)
    for (panel, strength, split), rows in groups.items():
        paired = {(r["method"], r["seed"]): r for r in rows}
        keys = {(m, s) for m in channel_transfer.PRIMARY for s in image_train.SEEDS}
        if set(paired) != keys or len(paired) != len(rows):
            raise ValueError("Expected one paired observation per method and seed")
        for metric in ("log_tar", "roc"):
            # Use integer TP counts before division to preserve exact ROC ties.
            key = "roc_tp" if metric == "roc" else metric
            scale = rows[0]["genuine"] if metric == "roc" else 1
            matched, channel = (
                np.array([paired[method, seed][key] for seed in image_train.SEEDS])
                for method in ("matched", "channel")
            )
            yield {
                "panel": panel,
                "strength": strength,
                "split": split,
                "metric": metric,
                "matched": matched.mean() / scale,
                "channel": channel.mean() / scale,
                "delta": (channel - matched).mean() / scale,
                "positive_seeds": int((channel > matched).sum()),
            }


def _summary(effects):
    groups = defaultdict(list)
    for row in effects:
        groups[row["panel"], row["strength"], row["metric"]].append(row)
    for (panel, strength, metric), rows in groups.items():
        if sorted(r["split"] for r in rows) != list(range(1, REPEATS + 1)):
            raise ValueError("Incomplete development resplits")
        delta = np.array([r["delta"] for r in rows])
        yield {
            "panel": panel,
            "strength": strength,
            "metric": metric,
            "splits": len(rows),
            "matched": np.mean([r["matched"] for r in rows]),
            "channel": np.mean([r["channel"] for r in rows]),
            "mean_delta": delta.mean(),
            "sd_delta": delta.std(ddof=1),
            "min_delta": delta.min(),
            "median_delta": np.median(delta),
            "max_delta": delta.max(),
            "wins": int((delta > 0).sum()),
            "ties": int((delta == 0).sum()),
            "losses": int((delta < 0).sum()),
        }


def run(runs: Path, out: Path):
    if out.exists():
        raise FileExistsError(out)
    points = []
    for panel in STRENGTHS:
        for seed in image_train.SEEDS:
            points.extend(_evaluate(panel, seed, *_development(runs, panel, seed)))
            print(panel, seed, flush=True)
    effects = list(_effects(points))
    summary = list(_summary(effects))
    out.mkdir(parents=True)
    metric_study._save(out / "points.csv", points)
    metric_study._save(out / "effects.csv", effects)
    metric_study._save(out / "summary.csv", summary)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--runs", type=Path, default=Path("runs"))
    parser.add_argument("--out", type=Path, required=True)
    run(**vars(parser.parse_args()))
