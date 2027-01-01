"""Transfer frozen DigiFace heads and four-seed fusion to the MUCT camera panel.

The three single-model baselines average rates across seeds within each draw.
All ensembles combine embeddings or scores before computing any ROC or cutoff.
"""

import argparse
from pathlib import Path

import numpy as np

from . import (
    camera_scores,
    camera_study,
    image_train,
    metric_study,
    quality_alignment,
    quality_fusion,
    quality_study,
)

METRICS = ("log_tar", "tar", "fmr", "roc")
ENSEMBLES = (
    "raw_mean",
    "raw",
    "graph_mean",
    "graph",
    "inverse",
    "mean_over_r",
    "raw_inverse",
    "raw_mean_over_r",
)
PAIRS = (
    ("single_graph", "single_raw"),
    ("single_both", "single_graph"),
    ("single_both", "single_raw"),
    ("raw_mean", "single_raw"),
    ("raw", "raw_mean"),
    ("graph_mean", "single_graph"),
    ("graph", "graph_mean"),
    ("graph", "single_graph"),
    ("inverse", "graph"),
    ("inverse", "graph_mean"),
    ("graph_mean", "raw_mean"),
    ("graph", "raw"),
    ("inverse", "raw_inverse"),
    ("inverse", "mean_over_r"),
    ("raw_inverse", "raw_mean_over_r"),
    ("raw_inverse", "raw"),
    ("raw_inverse", "raw_mean"),
    ("mean_over_r", "graph_mean"),
    ("raw_mean_over_r", "raw_mean"),
    ("mean_over_r", "raw_mean_over_r"),
)


def _dot(x):
    """Ordered 5-by-5 comparisons. C/R² is not unit length. Never clip this dot."""
    x = np.asarray(x, dtype=np.float64)
    if x.ndim != 4 or x.shape[1:3] != (2, 5) or not np.isfinite(x).all():
        raise ValueError("Expected finite [owner,2,5,d] vectors")
    a, b = (z.reshape(-1, x.shape[-1]) for z in x.transpose(1, 0, 2, 3))
    n = len(x)
    return (a @ b.T).reshape(n, 5, n, 5).transpose(0, 2, 1, 3).reshape(n, n, 25)


def _evaluate(x, draws, *, inverse=False):
    score = _dot if inverse else camera_scores._scores
    cal, check = camera_scores.split(x)
    w_cal, w_check = draws
    cuts = camera_scores._calibrate(score(cal), w_cal)
    test = score(check)
    same = np.eye(5, dtype=bool).ravel()
    parts = (test[:, :, same], test[:, :, ~same], test)
    rows = []
    for part in parts:
        measures = camera_scores._stratum(part, w_check, cuts)
        rows.append([measures[k] for k in METRICS])
    return np.array(rows)


def _measure(runs, panels, *, reps=2000):
    n = len(panels[0]) // 2
    draws = camera_scores._draws(n, n, reps, 7843, 5)
    samples = {}
    for key in ("raw", "graph", "both"):
        results = []
        for seed, panel in zip(image_train.SEEDS, panels, strict=True):
            x = (
                panel
                if key == "raw"
                else quality_study.head(runs, seed, key).encode(panel)
            )
            results.append(_evaluate(x, draws))
        samples[f"single_{key}"] = np.mean(results, axis=0)

    flat = [x.reshape(len(x), 10, -1) for x in panels]
    for key, vectors, scale in quality_fusion.variants(runs, flat):
        if key in ENSEMBLES:
            x = vectors.reshape(len(vectors), 2, 5, -1)
            samples[key] = _evaluate(x, draws, inverse=scale != 1)

    # Repeat both agreement corrections with the raw seeds' own rotation maps.
    rotations = np.load(runs / "quality/maps/raw.npy", allow_pickle=False)
    c, r = quality_fusion.consensus(flat, rotations)
    for key, vectors in (
        ("raw_inverse", c / r**2),
        ("raw_mean_over_r", quality_alignment.mean_scores(flat) / r),
    ):
        x = vectors.reshape(len(vectors), 2, 5, -1)
        samples[key] = _evaluate(x, draws, inverse=True)
    return samples


def _summary(draws):
    result = {}
    for key, values in zip(METRICS, draws, strict=True):
        lo, hi = np.quantile(values[1:], [0.025, 0.975])
        result.update({key: values[0], key + "_low": lo, key + "_high": hi})
    return result


def run(runs: Path, out: Path):
    if out.exists():
        raise FileExistsError(out)
    panels = [
        camera_study._panel("a0", seed, runs / "graph_full", runs / "multiview")
        for seed in image_train.SEEDS
    ]
    samples = _measure(runs, panels)
    rows, effects = [], []
    n = len(panels[0]) // 2
    for i, (name, k) in enumerate(zip(camera_scores.STRATA, (5, 20, 25), strict=True)):
        info = {
            "stratum": name,
            "genuine": n * k,
            "impostors": n * (n - 1) * k,
            "draws": samples["single_raw"].shape[-1] - 1,
        }
        for key, values in samples.items():
            rows.append({"method": key, **info, **_summary(values[i])})
        for left, right in PAIRS:
            effects.append(
                {
                    "lhs": left,
                    "rhs": right,
                    **info,
                    **_summary(samples[left][i] - samples[right][i]),
                }
            )
    out.mkdir(parents=True)
    metric_study._save(out / "scores.csv", rows)
    metric_study._save(out / "effects.csv", effects)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--runs", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    run(**vars(parser.parse_args()))
