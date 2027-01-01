"""Full-width orthogonal fusion and a validation-only screen of A0 ensembles.

Inputs must have the same owner and photo order across encoders. Numeric
embedding arrays alone cannot certify correspondence.
"""

import argparse
from pathlib import Path

import numpy as np

from ..reviews.teacher_study.analysis.compact_head import CompactHead
from . import image_train, image_verify, metric_study

_TRAIN = (1400, 32, 512)
_VALIDATION = {"balanced": (1000, 8, 512), "five": (2000, 5, 512)}


def _panels(xs):
    panels = tuple(np.asarray(x) for x in xs)
    if not panels or panels[0].ndim != 3 or not panels[0].size:
        raise ValueError("Expected nonempty [owner, view, feature] panels")
    if any(x.shape != panels[0].shape or x.dtype.kind not in "iuf" for x in panels):
        raise ValueError("Expected matched real embedding panels")
    return panels


def _unit(x):
    x = np.asarray(x, dtype=np.float64)
    norms = np.linalg.norm(x, axis=-1, keepdims=True)
    if not np.isfinite(norms).all() or np.any(norms < 1e-12):
        raise ValueError("Expected finite nonzero directions")
    return x / norms


def fit(xs, anchor=0):
    """Fit one orthogonal map per encoder from corresponding training images.

    Rows use the convention x @ R. Reflections are allowed. In a rank-deficient
    cross-product the SVD gives one minimizer and the null-space map is not unique.
    """
    xs = _panels(xs)
    if (
        isinstance(anchor, bool)
        or not isinstance(anchor, (int, np.integer))
        or not 0 <= anchor < len(xs)
    ):
        raise ValueError("Expected an anchor index in the model list")
    width = xs[0].shape[-1]
    target = _unit(xs[anchor]).reshape(-1, width)
    maps = np.empty((len(xs), width, width))
    maps[anchor] = np.eye(width)
    for i, x in enumerate(xs):
        if i != anchor:
            cross = _unit(x).reshape(-1, width).T @ target
            u, _, vh = np.linalg.svd(cross, full_matrices=False)
            maps[i] = u @ vh
    return maps


def fit_centroids(xs, anchor=0):
    """Fit to one unit centroid per training owner, ignoring within-owner order."""
    means = [_unit(x).mean(axis=1, keepdims=True) for x in _panels(xs)]
    return fit(means, anchor)


def transform(xs, rotations):
    """Rotate unit vectors, sum across encoders and normalize each image alone."""
    xs = _panels(xs)
    width = xs[0].shape[-1]
    maps = np.asarray(rotations)
    if maps.shape != (len(xs), width, width) or maps.dtype.kind not in "iuf":
        raise ValueError("Expected one real square map per encoder")
    maps = maps.astype(float, copy=False)
    if not np.isfinite(maps).all() or not np.allclose(
        maps.swapaxes(1, 2) @ maps, np.eye(width), rtol=0, atol=1e-6
    ):
        raise ValueError("Expected orthogonal maps")
    summed = np.zeros(xs[0].shape, dtype=float)
    for x, rotation in zip(xs, maps, strict=True):
        summed += _unit(x) @ rotation
    return _unit(summed)


def mean_scores(xs):
    """Unit concatenation whose dot product is the mean of per-model cosines."""
    xs = _panels(xs)
    joined = np.concatenate([_unit(x) for x in xs], axis=-1)
    joined /= np.sqrt(len(xs))
    return joined


def _checked(x, shape, head):
    if (
        x.shape != shape
        or x.dtype != np.float32
        or not np.allclose(np.linalg.norm(x, axis=2), 1, atol=1e-6, rtol=0)
    ):
        raise ValueError("Unexpected embedding layout or norms")
    return x if head is None else head.encode(x)


def _training_maps(original, heads):
    train = []
    for seed, head in heads.items():
        path = original / "fit" / f"seed-{seed}.npy"
        x = np.load(path, allow_pickle=False)
        train.append(_checked(x, _TRAIN, head))
    return {"image": fit(train), "centroid": fit_centroids(train)}


def _validation(frozen, work, heads, panel):
    xs = []
    for seed, head in heads.items():
        folder = f"seed-{seed}"
        path = (
            work / "balanced" / f"{folder}.npz"
            if panel == "balanced"
            else frozen / "five" / folder / "A0.npz"
        )
        with np.load(path, allow_pickle=False) as archive:
            xs.append(_checked(archive["val"], _VALIDATION[panel], head))
    return xs


def _methods(xs, rotations):
    yield "scores", mean_scores(xs)
    for name, maps in rotations.items():
        yield name, transform(xs, maps[: len(xs)])


def _rates(z):
    # Only empirical ranks are used. The dummy cuts bypass threshold fitting.
    weights = np.ones((1, len(z)), dtype=np.int64)
    rates = image_verify._measure(z, weights, np.ones((1, 2)))
    return {key: float(rates[key][0]) for key in ("log_tar", "roc_1000")}


def run(original, frozen, work, out):
    """Compare nested seed prefixes on validation only. Rates are fractions."""
    if out.exists():
        raise FileExistsError(out)
    seeds = image_train.SEEDS
    rows = []
    for base in ("raw", "graph"):
        heads = dict.fromkeys(seeds)
        if base == "graph":
            for seed in seeds:
                head = CompactHead.load(work / "score-a0" / f"{seed}-full.npz")
                if head.matrix.shape != (_TRAIN[-1], _TRAIN[-1]):
                    raise ValueError("Expected full-width graph heads")
                heads[seed] = head
        # Each map depends only on that model and the first seed.
        rotations = _training_maps(original, heads)
        for panel in _VALIDATION:
            xs = _validation(frozen, work, heads, panel)
            for k in range(2, len(xs) + 1):
                for name, z in _methods(xs[:k], rotations):
                    rows.append(
                        {
                            "panel": panel,
                            "base": base,
                            "models": k,
                            "seeds": "+".join(map(str, seeds[:k])),
                            "method": name,
                            "owners": z.shape[0],
                            "views": z.shape[1],
                            "width": z.shape[2],
                            **_rates(z),
                        }
                    )
    out.parent.mkdir(parents=True, exist_ok=True)
    metric_study._save(out, rows)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("original", "frozen", "work", "out"):
        parser.add_argument("--" + key, type=Path, required=True)
    run(**vars(parser.parse_args()))
