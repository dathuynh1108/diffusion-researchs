"""Evaluate same-width metrics on unseen MUCT identities and the third lighting set."""

import argparse
import csv
from collections import defaultdict
from pathlib import Path

import numpy as np

from ..reviews.teacher_study.analysis.compact_head import CompactHead
from . import (
    camera_scores,
    image_train,
    metric_head,
    metric_study,
    pose_parity,
    quality_muct,
)
from .quality_alignment import _unit


def flipped_scatter(x, flip, permute=False):
    """The two terms are exact covariance components, before trace scaling."""
    x, flip = _unit(x), _unit(flip)
    mean = (x + flip) / 2
    delta = (x - flip) / 2
    if permute:
        delta = delta[..., np.random.default_rng(7901).permutation(x.shape[-1])]
    within = metric_head._within(mean.reshape(len(x), -1, x.shape[-1]))
    return metric_head._unit_trace(within + metric_head._gram(delta))


def heads(x, flip, both):
    """Fit using only the first 69 development people. Identity is not an inference input."""
    d = x.shape[-1]
    yield "raw", CompactHead(np.eye(d), np.zeros(d))
    grid = {
        "wccn": 100,
        "augmented": 100,
        "total": 300 if both else 100,
        "total_aug": 300,
    }
    for name, center, cov in pose_parity.scatters(x, flip, both):
        if name not in grid:
            continue
        if name == "augmented":
            np.testing.assert_allclose(
                cov, flipped_scatter(x, flip), rtol=0, atol=1e-12
            )
        yield name, head(cov, center, grid[name])
    yield "permuted", head(flipped_scatter(x, flip, True), center, 100)


def head(cov, center, strength):
    vals, axes = np.linalg.eigh(cov)
    scales = 1 / np.sqrt(1 + strength * len(vals) * vals.clip(min=0))
    return CompactHead((axes * scales) @ axes.T, center)


def inputs(runs, seed):
    raw, flip = pose_parity.data(runs, seed)
    base = runs / "multiview/middle"
    aug = runs / "multiview/middle-flip"
    with (aug / "audit.csv").open() as f:
        (audit,) = (r for r in csv.DictReader(f) if int(r["seed"]) == seed)
    files = {
        "owners": base / "owners.npy",
        "vectors": base / f"seed-{seed}.npy",
        "flipped": aug / f"seed-{seed}-flip.npy",
    }
    if any(image_train.sha(path) != audit[k] for k, path in files.items()):
        raise ValueError("Middle light archive mismatch")
    owners, extra, reflected = (np.load(p, allow_pickle=False) for p in files.values())
    dev, check = camera_scores.split(np.arange(len(raw)))
    if len(np.unique(owners)) != 199 or not np.isin(owners, np.arange(len(raw))).all():
        raise ValueError("Unexpected third light owner positions")
    mask = np.isin(owners, check)
    if mask.sum() != 100 or len(dev) != 138 or len(check) != 138:
        raise ValueError("Unexpected owner split")
    middle = (extra[mask, None], reflected[mask, None])
    return (raw, flip), dev[:69], dev[69:], check, owners[mask], middle


def score_sets(endpoints, middle):
    """All 25 cross-camera attempts for each distinct lighting-group pair."""
    if middle is None:
        return camera_scores._scores(endpoints)
    if middle.shape != endpoints[:, 0].shape:
        raise ValueError("Unpaired middle views")
    return np.concatenate(
        [
            camera_scores._scores(np.stack((x, middle), axis=1))
            for x in endpoints.transpose(1, 0, 2, 3)
        ],
        axis=2,
    )


def evaluate(scores, weights, cutoff):
    same = np.tile(np.eye(5, dtype=bool).ravel(), scores.shape[2] // 25)
    point = {}
    targets = np.full(len(weights), cutoff)
    for key, mask in (("same", same), ("cross", ~same)):
        row = camera_scores._stratum(scores[:, :, mask], weights[:1], targets[:1])
        point.update({key + "_" + k: row[k][0] for k in quality_muct.METRICS})
    result = camera_scores._stratum(scores, weights, targets)
    return point, np.stack([result[k] for k in quality_muct.METRICS])


def contrasts(samples):
    for key, arr in samples.items():
        panel, mode, method = key
        if method != "augmented":
            continue
        for other in ("wccn", "permuted", "raw", "total", "total_aug"):
            delta = np.stack(arr) - np.stack(samples[panel, mode, other])
            avg = delta.mean(axis=0)
            yield {
                "panel": panel,
                "mode": mode,
                "lhs": method,
                "rhs": other,
                "positive_seeds": int((delta[:, 0, 0] > 0).sum()),
                "log_tar_lower_4": np.quantile(avg[0, 1:], 0.0125)
                if other == "wccn"
                else "",
                **quality_muct._summary(avg),
            }


def run(runs, out, models):
    out.mkdir(parents=True)
    models.mkdir(parents=True)
    samples = defaultdict(list)
    points = []
    draws = {
        name: camera_scores._draws(69, n, 2000, rng, 5)[1]
        for name, n, rng in (("ends", 138, 7902), ("middle", 100, 7903))
    }
    for seed in image_train.SEEDS:
        pair, fit, cal, check, subset, middle = inputs(runs, seed)
        for both, mode in ((False, "one"), (True, "two")):
            x = pose_parity.head_inputs(*pair, both)
            y = pose_parity.head_inputs(*middle, both)[:, 0]
            for method, model in heads(pair[0][fit], pair[1][fit], both):
                z = model.encode(x)
                cut = camera_scores._calibrate(
                    camera_scores._scores(z[cal]), np.ones((1, len(cal)), int)
                )[0]
                if method == "augmented":
                    path = models / f"{mode}-{seed}.npz"
                    model.save(path)
                    np.testing.assert_array_equal(CompactHead.load(path).encode(x), z)
                for name, ix, extra in (
                    ("ends", check, None),
                    ("middle", subset, model.encode(y)),
                ):
                    scores = score_sets(z[ix], extra)
                    point, stats = evaluate(scores, draws[name], cut)
                    samples[name, mode, method].append(stats)
                    n, k = len(ix), scores.shape[-1]
                    points.append(
                        {
                            "seed": seed,
                            "panel": name,
                            "mode": mode,
                            "method": method,
                            "cut": cut,
                            "genuine": n * k,
                            "impostors": n * (n - 1) * k,
                            **point,
                            **dict(zip(quality_muct.METRICS, stats[:, 0], strict=True)),
                        }
                    )
            print(seed, mode, flush=True)
    metric_study._save(out / "points.csv", points)
    metric_study._save(out / "effects.csv", list(contrasts(samples)))
    metric_study._save(
        out / "scores.csv",
        [
            {
                "panel": p,
                "mode": mode,
                "method": key,
                **quality_muct._summary(np.mean(a, axis=0)),
            }
            for (p, mode, key), a in samples.items()
        ],
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("runs", "out", "models"):
        parser.add_argument("--" + name, type=Path, required=True)
    run(**vars(parser.parse_args()))
