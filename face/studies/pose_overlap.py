"""Do MUCT impostor rankings persist on different photos of the same roster?

First lighting predicts last lighting, separately in each owner split. Each row
holds the anchor fixed and excludes its true mate. Camera pairs are ordered.
These are descriptive retrieval rates, not FMR or independent Bernoulli trials.
"""

import argparse
from collections import defaultdict
from itertools import product
from pathlib import Path
from typing import NamedTuple

import numpy as np

from . import camera_scores, camera_study, image_train, metric_study, quality_alignment

CAMERAS = range(5)
PAIRS = tuple(product(CAMERAS, repeat=2))
METRICS = ("top1", "top5", "other_anchor", "tail_overlap", "tail_in_top5")


class _Ranks(NamedTuple):
    first: np.ndarray
    five: np.ndarray
    tail: np.ndarray


def _budget(n):
    # Keep both directions of a symmetric centroid pair.
    return 2 * (n * (n - 1) // 2000)


def _ranks(a, b):
    s = a @ b.T
    np.fill_diagonal(s, -np.inf)
    n = len(s)
    k = _budget(n)
    if not k:
        raise ValueError("Too few owners to resolve the 0.1% impostor tail")
    row = np.partition(s, (-5, -1), axis=1)
    five = s >= row[:, -5, None]
    tail = s >= np.partition(s.ravel(), -k)[-k]
    if (
        not np.all((s == row[:, -1:]).sum(1) == 1)
        or not np.all(five.sum(1) == 5)
        or tail.sum() != k
    ):
        raise ValueError("Tied impostors at a rank boundary")
    return _Ranks(s.argmax(1), five, tail)


def _hits(source, target):
    """Recover target's top impostor and top 0.1% of ordered impostor scores."""
    j = target.first
    n = len(j)
    hit = source.first == j
    # How often would another source anchor also nominate target impostor j?
    # Remove the actual anchor i and j itself, whose own match is ineligible.
    other = (np.bincount(source.first, minlength=n)[j] - hit) / (n - 2)
    return np.array(
        [
            hit.mean(),
            source.five[np.arange(n), j].mean(),
            other.mean(),
            source.tail[target.tail].mean(),
            source.five[target.tail].mean(),
        ]
    )


def _controls(i, j):
    """Keep the same/cross relation when changing both cameras."""
    other = [c for c in CAMERAS if c not in (i, j)]
    yield "matched", [(i, j)]
    yield (
        "disjoint",
        [(a, b) for a, b in product(other, repeat=2) if (a == b) == (i == j)],
    )
    if i != j:
        yield "change_query", [(c, j) for c in other]
        yield "change_gallery", [(i, c) for c in other]
        yield "swapped", [(j, i)]


def _centroid(first, cameras):
    z = quality_alignment._unit(first[:, cameras].mean(axis=1))
    return _ranks(z, z)


def _probes(x):
    if x.ndim != 4 or x.shape[1:3] != (2, 5):
        raise ValueError("Expected two lights and five cameras")
    first, last = quality_alignment._unit(x).transpose(1, 0, 2, 3)
    sources = {(i, j): _ranks(first[:, i], first[:, j]) for i, j in PAIRS}
    pooled = _centroid(first, list(CAMERAS))
    for i, j in PAIRS:
        target = _ranks(last[:, i], last[:, j])
        for name, pairs in _controls(i, j):
            yield (
                i,
                j,
                name,
                len(pairs),
                np.mean([_hits(sources[p], target) for p in pairs], axis=0),
            )
        yield i, j, "centroid", 1, _hits(pooled, target)
        other = _centroid(first, [c for c in CAMERAS if c not in (i, j)])
        yield i, j, "centroid_disjoint", 1, _hits(other, target)


def _rows(panel, seed, split):
    n = len(panel)
    for i, j, name, views, values in _probes(panel):
        yield {
            "split": split,
            "seed": seed,
            "stratum": "same" if i == j else "cross",
            "query_camera": "abcde"[i],
            "gallery_camera": "abcde"[j],
            "source": name,
            "source_pairs": views,
            "owners": n,
            "tail_pairs": _budget(n),
            **dict(zip(METRICS, values, strict=True)),
        }


def _summary(rows):
    groups = defaultdict(list)
    for r in rows:
        groups[r["split"], r["stratum"], r["source"]].append(r)
    for (split, stratum, source), group in groups.items():
        seeds = sorted({r["seed"] for r in group})
        out = {
            "split": split,
            "stratum": stratum,
            "source": source,
            "seeds": len(seeds),
            "target_pairs": len(group) // len(seeds),
        }
        for key in METRICS:
            vals = [np.mean([r[key] for r in group if r["seed"] == s]) for s in seeds]
            out.update(
                {key: np.mean(vals), key + "_min": min(vals), key + "_max": max(vals)}
            )
        yield out


def run(runs: Path, out: Path):
    if out.exists():
        raise FileExistsError(out)
    panels = {
        seed: camera_scores.split(
            camera_study._panel("a0", seed, runs / "graph_full", runs / "multiview")
        )
        for seed in image_train.SEEDS
    }
    rows = []
    for index, split in enumerate(("cal", "check")):
        for seed, halves in panels.items():
            rows.extend(_rows(halves[index], seed, split))
    out.mkdir(parents=True)
    metric_study._save(out / "cameras.csv", rows)
    metric_study._save(out / "summary.csv", list(_summary(rows)))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--runs", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    run(**vars(parser.parse_args()))
