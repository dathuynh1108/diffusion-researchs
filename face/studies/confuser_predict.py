"""MUCT development only. Predict the strongest impostor after a light change.

For each ordered camera pair, the score is C + w(V - C). C is cosine of
unit five-view centroids and V is the corresponding individual-view cosine.
Fit w on other owners, separately by seed and direction. Only source photos
enter predictions. Rates are conditional on the fixed validation roster.
With --controls, add pooled scores and direction-specific vector averaging
and export only aggregate results for this follow-up.
"""

import argparse
from collections import defaultdict
from pathlib import Path

import numpy as np

from . import (
    channel_resplit,
    channel_screen,
    channel_transfer,
    image_train,
    metric_study,
    pose_overlap,
)
from .channel_conditions import REPORT, row
from .quality_alignment import _unit


def _positions(runs):
    """Translate screened archive rows to positions in the original dev slice."""
    (fit, val, _), _ = channel_screen.screen(runs, "muct")
    train, valid, _ = channel_transfer.split("muct")
    if (
        not np.isin(fit, train).all()
        or not np.isin(val, valid).all()
        or len(np.union1d(fit, val)) != len(fit) + len(val)
    ):
        raise ValueError("Expected separate screened training and validation owners")
    return (
        np.flatnonzero(np.isin(train, fit)),
        len(train) + np.flatnonzero(np.isin(valid, val)),
    )


def _weight(centroid, view, target):
    """Constrained least squares with an intercept, irrelevant to within-pair ranks."""
    impostor = ~np.eye(len(centroid), dtype=bool)
    x = (view - centroid)[impostor]
    y = (target - centroid)[impostor]
    x -= x.mean()
    y -= y.mean()
    variance = x @ x
    if variance == 0:
        raise ValueError("No variation in training view deviations")
    return np.clip((x @ y) / variance, 0, 1)


def _mixed_ranks(center, query, gallery, w):
    # Concatenation realizes the weighted sum of cosines exactly and lets the
    # original overlap study own self-exclusion, tie checks and tail budgets.
    base = np.sqrt(1 - w) * center
    return pose_overlap._ranks(
        np.hstack((base, np.sqrt(w) * query)),
        np.hstack((base, np.sqrt(w) * gallery)),
    )


def _sources(train_source, train_target, source):
    center = _unit(train_source.mean(axis=1))
    train_c = center @ center.T
    pooled = _unit(source.mean(axis=1))
    for i, j in pose_overlap.PAIRS:
        w = _weight(
            train_c,
            train_source[:, i] @ train_source[:, j].T,
            train_target[:, i] @ train_target[:, j].T,
        )
        q, g = source[:, i], source[:, j]
        yield (
            (i, j),
            {
                "view": (1.0, pose_overlap._ranks(q, g)),
                "equal": (0.5, _mixed_ranks(pooled, q, g, 0.5)),
                "fitted": (w, _mixed_ranks(pooled, q, g, w)),
            },
        )


def _query_hits(ranks, truth):
    j = truth.first
    return np.column_stack((ranks.first == j, ranks.five[np.arange(len(j)), j]))


def _controls(source):
    """Use all five source views, without looking at the destination slot."""
    mean = source.mean(1)
    scores = np.einsum("ipd,jqd->ijpq", source, source, optimize=True)
    axes = (2, 3)
    # Project each row onto the identity basis to reuse the original ranker
    # for nonlinear scores that are already in owner-by-owner matrix form.
    basis = np.eye(len(source))
    pooled = {
        "raw_mean": pose_overlap._ranks(mean, mean),
        "maximum": pose_overlap._ranks(scores.max(axes), basis),
        "mean_plus_sd": pose_overlap._ranks(
            scores.mean(axes) + scores.std(axes), basis
        ),
    }
    double = _unit(mean[:, None] + source / 5)
    equal = _unit(_unit(mean)[:, None] + source)
    for i, j in pose_overlap.PAIRS:
        yield (
            (i, j),
            {
                **pooled,
                "double_view": pose_overlap._ranks(double[:, i], double[:, j]),
                "equal_vector": pose_overlap._ranks(equal[:, i], equal[:, j]),
            },
        )


def _rows(train, val, seed, controls=False):
    for slot, direction in enumerate(("first_to_last", "last_to_first")):
        source, target = val[:, slot], val[:, 1 - slot]
        estimates = dict(_sources(train[:, slot], train[:, 1 - slot], source))
        centroid = pose_overlap._centroid(source, list(pose_overlap.CAMERAS))
        extra = dict(_controls(source)) if controls else {}
        for i, j in pose_overlap.PAIRS:
            truth = pose_overlap._ranks(target[:, i], target[:, j])
            info = {
                "split": direction,
                "seed": seed,
                "stratum": "same" if i == j else "cross",
                "query_camera": "abcde"[i],
                "gallery_camera": "abcde"[j],
                "fit": len(train),
                "owners": len(val),
                "tail_pairs": pose_overlap._budget(len(val)),
            }
            scores = {"centroid": (0.0, [centroid])}
            # Swap both source camera roles to every compatible disjoint pair.
            # Average recovery rates, not the scores of multiple predictions.
            others = dict(pose_overlap._controls(i, j))["disjoint"]
            for method, (w, ranks) in estimates[i, j].items():
                scores[method] = w, [ranks]
                mismatched = [estimates[p][method] for p in others]
                scores[method + "_disjoint"] = (
                    np.mean([v for v, _ in mismatched]),
                    [r for _, r in mismatched],
                )
            for name, ranks in extra.get((i, j), {}).items():
                scores[name] = None, [ranks]
            for name, (weight, predictions) in scores.items():
                hits = np.mean(
                    [pose_overlap._hits(p, truth) for p in predictions], axis=0
                )
                per_query = np.mean(
                    [_query_hits(p, truth) for p in predictions], axis=0
                )
                yield (
                    {
                        **info,
                        "source": name,
                        "view_weight": weight,
                        **dict(zip(pose_overlap.METRICS, hits, strict=True)),
                    },
                    per_query,
                )


def _effects(queries):
    """Paired query bootstrap, fixed gallery. Pool both directions before resampling."""
    avg = {name: np.mean(hits, axis=0) for name, hits in queries.items()}
    n = len(avg["centroid"])
    weights = (
        np.random.default_rng(207).multinomial(n, np.full(n, 1 / n), size=10000) / n
    )
    comparisons = [
        ("equal", "centroid"),
        ("equal", "view"),
        ("equal", "equal_disjoint"),
        ("fitted", "centroid"),
        ("fitted", "equal"),
    ]
    if "double_view" in queries:
        comparisons.extend([("equal", "double_view"), ("equal", "equal_vector")])
    for method, control in comparisons:
        delta = avg[method] - avg[control]
        lower, upper = np.quantile(weights @ delta, [0.025, 0.975], axis=0)
        for i, metric in enumerate(("top1", "top5")):
            yield {
                "stratum": "cross",
                "split": "both",
                "method": method,
                "control": control,
                "metric": metric,
                "queries": n,
                "delta": delta[:, i].mean(),
                "lo": lower[i],
                "hi": upper[i],
            }


def run(runs: Path, out: Path, controls: bool = False):
    if out.exists():
        raise FileExistsError(out)
    fit, val = _positions(runs)
    points = []
    queries = defaultdict(list)
    for seed in image_train.SEEDS:
        expected = row(REPORT / "layers/audit.csv", panel="muct", seed=seed)
        if (
            image_train.sha(runs / f"quality/layers/muct-{seed}.npz")
            != expected["features"]
        ):
            raise ValueError("Unexpected MUCT feature cache")
        z, _ = channel_resplit._development(runs, "muct", seed)
        original = z[:, 0].reshape(len(z), 2, 5, -1)
        used = original[np.r_[fit, val]].reshape(-1, original.shape[-1])
        if len(np.unique(used, axis=0)) != len(used):
            raise ValueError("Repeated original embeddings across development images")
        for point, hits in _rows(original[fit], original[val], seed, controls):
            points.append(point)
            if point["stratum"] == "cross":
                queries[point["source"]].append(hits)
    both = [dict(r, split="both") for r in points]
    summary = list(pose_overlap._summary(points + both))
    out.mkdir(parents=True)
    if not controls:
        metric_study._save(out / "cameras.csv", points)
    metric_study._save(out / "summary.csv", summary)
    metric_study._save(out / "effects.csv", list(_effects(queries)))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--runs", type=Path, default=Path("runs"))
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--controls", action="store_true")
    run(**vars(parser.parse_args()))
