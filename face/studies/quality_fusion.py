"""Paired evaluation of unit-vector fusion and agreement normalization."""

import argparse
from pathlib import Path

import numpy as np

from . import balanced_scores, image_train, image_verify, metric_study
from . import quality_alignment as align
from . import quality_study as study


def _encode(runs, arrays, method):
    if method == "raw":
        return arrays
    return [
        study.head(runs, s, method).encode(x)
        for s, x in zip(image_train.SEEDS, arrays, strict=True)
    ]


def fit_maps(runs, out):
    out.mkdir(parents=True, exist_ok=False)
    xs = [
        np.load(runs / "graph_full" / "fit" / f"seed-{s}.npy", allow_pickle=False)
        for s in image_train.SEEDS
    ]
    if any(x.shape != (1400, 32, 512) for x in xs):
        raise ValueError("Unexpected training set")
    for method in ("graph", "raw", "both"):
        z = _encode(runs, xs, method)
        np.save(out / f"{method}.npy", align.fit(z))
        if method == "graph":
            np.save(out / "centroids.npy", align.fit_centroids(z))
            for i, s in enumerate(image_train.SEEDS[1:], start=1):
                np.save(out / f"anchor{s}.npy", align.fit(z, anchor=i))
        del z


def consensus(xs, rotations):
    c = sum(align._unit(x) @ r for x, r in zip(xs, rotations, strict=True)) / len(xs)
    r = np.linalg.norm(c, axis=-1, keepdims=True)
    if not np.isfinite(r).all() or r.min() < 1e-8:
        raise ValueError("Degenerate alignment")
    return c, r


def variants(runs, xs):
    maps = runs / "quality" / "maps"

    def load(name):
        return np.load(maps / f"{name}.npy", allow_pickle=False)

    for method in ("raw", "both", "graph"):
        z = _encode(runs, xs, method)
        yield method + "_mean", align.mean_scores(z), 1
        yield method, align.transform(z, load(method)), 1
    yield "unaligned", align._unit(sum(align._unit(x) for x in z)), 1
    for name in ("centroids", *(f"anchor{s}" for s in image_train.SEEDS[1:])):
        yield name, align.transform(z, load(name)), 1
    c, r = consensus(z, load("graph"))
    yield "dot", c, 8
    yield "mean_over_r", align.mean_scores(z) / r, 8
    yield "inverse", c / r**2, 8
    random = np.random.default_rng(1541).permutation(r.ravel()).reshape(r.shape)
    yield "permuted", c / random, 8


def effects(scores):
    family = [
        ("dot", "graph_mean"),
        ("graph", "dot"),
        ("mean_over_r", "graph_mean"),
        ("graph", "mean_over_r"),
        ("inverse", "graph"),
    ]
    width = balanced_scores.radius(np.stack([scores[a] - scores[b] for a, b in family]))
    for a, b in [
        ("graph", "graph_mean"),
        *family,
        ("graph", "permuted"),
        ("graph", "unaligned"),
        ("graph", "centroids"),
        ("graph", "raw"),
        ("raw", "raw_mean"),
        ("both", "graph"),
        ("both", "both_mean"),
        ("inverse", "graph_mean"),
        *((f"anchor{s}", "graph") for s in image_train.SEEDS[1:]),
    ]:
        yield study.contrast(
            a + "-" + b, scores[a] - scores[b], width if (a, b) in family else None
        )


def run(runs, panel, out):
    xs, ys = zip(
        *(study.panel_data(runs, panel, s) for s in image_train.SEEDS), strict=True
    )
    draws = image_verify._draws(
        len(xs[0]), len(ys[0]), 1000, study.RNG[panel], xs[0].shape[1]
    )
    rows = []
    areas = {}
    for (k, x, scale), (key, y, factor) in zip(
        variants(runs, xs), variants(runs, ys), strict=True
    ):
        if k != key or factor != scale:
            raise ValueError("Variant mismatch")
        point, areas[k] = study.measure(x, y, draws, scale=scale)
        norms = np.linalg.norm(y, axis=-1)
        rows.append(
            dict(
                method=k,
                **point,
                min_norm=norms.min(),
                mean_norm=norms.mean(),
                max_norm=norms.max(),
            )
        )
        print(panel, k, point["log_tar"], flush=True)
        del x, y
    out.mkdir(parents=True, exist_ok=True)
    metric_study._save(out / "scores.csv", rows)
    metric_study._save(out / "effects.csv", list(effects(areas)))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--panel", choices=(*study.RNG, "fit"), required=True)
    for k in ("runs", "out"):
        parser.add_argument("--" + k, type=Path, required=True)
    args = parser.parse_args()
    if args.panel == "fit":
        fit_maps(args.runs, args.out)
    else:
        run(**vars(args))
