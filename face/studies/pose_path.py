"""Ordinal FEI rotation, held-view interpolation and equal-count path controls."""

import argparse
import hashlib
from itertools import combinations, pairwise, permutations
from pathlib import Path

import numpy as np

from ..artifacts import write_json
from .connectivity_eval import _write
from .pose_data import ROOT, SEED
from .pose_templates import affine, arcs, first_cut, unit
from .score import read, require

VIEWS = (0, 3, 6, 9)
TEST = (1, 2, 4, 5, 7, 8)
PATHS = tuple(p for p in permutations(range(4)) if p[0] < p[-1])
NAMES = ["path_" + "".join(str(VIEWS[i] + 1) if i < 3 else "X" for i in path) for path in PATHS]


def data(folder):
    info = read(folder / "metadata.json")
    z = np.load(folder / "embeddings.npy", allow_pickle=False)
    g = np.load(folder / "geometry.npy", allow_pickle=False)
    require(
        z.shape == (200, 14, 512)
        and g.shape == (200, 14, 2)
        and hashlib.sha256(z).hexdigest() == info["sha256"]
        and hashlib.sha256(g).hexdigest() == info["geometry_sha256"],
        "Changed FEI inputs",
    )
    require(
        (g[:, :10, 0] >= 0.5).all()
        and (np.abs(np.linalg.norm(z[:, :10], axis=2) - 1) < 1e-5).all(),
        "Incomplete rotation series",
    )
    return unit(z[:, :10].astype(np.float64)), g[:, :10, 1], info


def geometry(z, proxy):
    """Every undirected edge appears with probability 2/n in a random path."""
    n = z.shape[1]
    angle = np.arccos((z @ z.swapaxes(1, 2)).clip(-1, 1))
    i, j = np.triu_indices(n, k=1)
    actual = angle[:, np.arange(n - 1), np.arange(1, n)].sum(1)
    expected = 2 * angle[:, i, j].sum(1) / n
    signs = np.diff(proxy, axis=1) > 0
    stats = {
        "people": len(z),
        "increasing_steps": int(signs.sum()),
        "steps": int(signs.size),
        "fully_ordered": int(signs.all(1).sum()),
        "arc_length": float(actual.mean()),
        "permutation_expectation": float(expected.mean()),
        "shorter": int((actual < expected).sum()),
        "ratio_of_means": float(actual.mean() / expected.mean()),
        "end_distance": float(angle[:, 0, -1].mean()),
    }
    rows = []
    for a, b in zip(i, j, strict=True):
        rows.append(
            {
                "left": a + 1,
                "right": b + 1,
                "gap": b - a,
                "mean_angle": angle[:, a, b].mean(),
                "mean_cosine": np.cos(angle[:, a, b]).mean(),
                "median_cosine": np.median(np.cos(angle[:, a, b])),
            }
        )
    return stats, rows


def matrices(z):
    refs = z[:, VIEWS]
    q = z[:, TEST].reshape(-1, z.shape[-1])
    knots = [refs[:, i] for i in range(4)]
    dots = [q @ x.T for x in knots]
    segment = {(a, b): arcs(q, knots[a], knots[b]) for a, b in combinations(range(4), 2)}
    result = {
        "mean": q @ unit(refs.mean(1)).T,
        "best": np.maximum.reduce(dots),
        "affine": affine(q, refs),
        "all_arcs": np.maximum.reduce(list(segment.values())),
    }
    for name, path in zip(NAMES, PATHS, strict=True):
        result[name] = np.maximum.reduce(
            [segment[tuple(sorted((a, b)))] for a, b in pairwise(path)]
        )
    # Privileged bracket via view index. Spherical interpolation at nominal fractions.
    curve = []
    for t in TEST:
        start = t // 3
        a, b = knots[start], knots[start + 1]
        theta = np.arccos(np.clip((a * b).sum(1, keepdims=True), -1, 1))
        f = (t % 3) / 3
        target = unit(
            (1 - f) * np.sinc((1 - f) * theta / np.pi) * a + f * np.sinc(f * theta / np.pi) * b
        )
        curve.append(z[:, t] @ target.T)
    result["known_index"] = np.stack(curve, axis=1).reshape(len(q), len(z))
    return {k: a.reshape(len(z), len(TEST), len(z)) for k, a in result.items()}


def fold_scores(x, ids):
    # Probes remain nested within person in each held-out fold.
    local = x[ids][:, :, ids]
    n = len(ids)
    same = np.eye(n, dtype=bool)
    rows = local.swapaxes(1, 2)
    return rows[same].ravel(), rows[~same].ravel()


def compare(x, folds):
    n = len(x)
    genuine = x[np.arange(n), :, np.arange(n)]
    best = x.max(2)
    top = (genuine == best) / (x == best[:, :, None]).sum(2)
    impostor = np.where(np.eye(n, dtype=bool)[:, None, :], -np.inf, x).max(2)
    m = genuine - impostor
    chunks = [fold_scores(x, ids) for ids in folds]
    normalized = []
    for i, (same, different) in enumerate(chunks):
        cutoff = first_cut([b for j, (_, b) in enumerate(chunks) if i != j])
        normalized.append(
            {
                "fold": i + 1,
                "genuine": len(same),
                "impostor": len(different),
                "cutoff": cutoff,
                "true_accepts": int((same >= cutoff).sum()),
                "false_accepts": int((different >= cutoff).sum()),
            }
        )
    totals = {
        k: sum(r[k] for r in normalized)
        for k in ("genuine", "impostor", "true_accepts", "false_accepts")
    }
    return (
        {
            "rank1": top.mean(),
            "errors": top.size - top.sum(),
            "score": genuine.mean(),
            "hardest": impostor.mean(),
            "margin": m.mean(),
            **totals,
            "tar": totals["true_accepts"] / totals["genuine"],
            "far": totals["false_accepts"] / totals["impostor"],
        },
        normalized,
        (top.mean(1), m.mean(1)),
    )


def contrasts(paired):
    actual = paired[NAMES[0]]
    rng = np.random.default_rng(SEED)
    ix = rng.integers(len(actual[0]), size=(10000, len(actual[0])))
    controls = {name: paired[name] for name in ("mean", "best", "all_arcs", "known_index")}
    controls["mean_unordered"] = np.mean([paired[k] for k in NAMES[1:]], axis=0)
    for key, ref in controls.items():
        for i, metric in enumerate(("rank1", "margin")):
            diff = actual[i] - ref[i]
            lo, hi = np.quantile(diff[ix].mean(1), [0.025, 0.975])
            yield {
                "control": key,
                "metric": metric,
                "ordered_minus_control": diff.mean(),
                "lo": lo,
                "hi": hi,
            }


def run(folder, output):
    if output.exists():
        raise FileExistsError(output)
    z, proxy, meta = data(folder)
    stats, links = geometry(z, proxy)
    folds = np.random.default_rng(SEED).permutation(len(z)).reshape(5, 40)
    summary = []
    rows = []
    paired = {}
    for method, x in matrices(z).items():
        rates, panels, paired[method] = compare(x, folds)
        summary.append({"method": method, **rates})
        rows.extend({"method": method, **p} for p in panels)
    output.mkdir(parents=True)
    write_json(output / "extraction.json", meta)
    write_json(output / "geometry.json", stats)
    _write(output / "distances.csv", links)
    _write(output / "folds.csv", rows)
    _write(output / "summary.csv", summary)
    _write(output / "paired.csv", list(contrasts(paired)))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--folder", type=Path, default=ROOT / "fei_data")
    p.add_argument("--output", type=Path, default=ROOT / "paths")
    run(**vars(p.parse_args()))
