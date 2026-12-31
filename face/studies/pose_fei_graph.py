"""Compare ordinal FEI reference sets on identical profile probes and frontal targets."""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np

from .connectivity_eval import _write
from .distance_decisions import scores
from .pose_fei import OUTPUT

GALLERIES = {"front": (5, 6), "intermediate": (3, 8), "profile": (2, 9)}
UNLABELED = ("cosine", "centroid", "h2_sym", "sym_a0", "dd2_a0")
SEED = 8723


def load(root):
    meta = json.loads((root / "metadata.json").read_text(encoding="utf-8"))
    raw = np.load(root / "embeddings.npy", allow_pickle=False)
    if (
        raw.shape != (200, 14, 512)
        or raw.dtype != np.float32
        or hashlib.sha256(raw).hexdigest() != meta["sha256"]
        or any(meta["views"][str(i)]["accepted"] != 200 for i in range(1, 14))
    ):
        raise ValueError("Unexpected FEI embedding inventory")
    z = raw[:, :13].astype(np.float64)
    norm = np.linalg.norm(z, axis=-1, keepdims=True)
    if not np.allclose(norm, 1, atol=1e-5, rtol=0):
        raise ValueError("Expected usable unit vectors in views 1 through 13")
    return z / norm


def panel_scores(z, views):
    """Score two probes per subject against every local enrollment."""
    if len(views) != 2 or len({*views, 1, 10, 11}) != 5:
        raise ValueError("Require two views disjoint from all three endpoints")
    probes = np.concatenate([z[:, 0], z[:, 9]])
    target = z[:, 10]
    refs = z[:, np.asarray(views) - 1]
    graph = scores(np.vstack((probes, target)), refs.reshape(-1, z.shape[2]), k=30)
    values = {k: graph[k][: len(probes), len(probes) :] for k in UNLABELED}
    for key, template in (
        ("prototype2", refs.sum(axis=1)),
        ("prototype3", refs.sum(axis=1) + target),
    ):
        unit = template / np.linalg.norm(template, axis=1, keepdims=True)
        values[key] = probes @ unit.T
    if any(not np.isfinite(x).all() for x in values.values()):
        raise ValueError("Non-finite score")
    return values


def cutoff(negatives):
    """Accept >= cutoff, rejecting all ties on the first excluded score."""
    k = len(negatives) // 100
    return float(np.nextafter(-np.partition(-negatives, k)[k], np.inf))


def measure(z):
    groups = np.random.default_rng(SEED).permutation(200).reshape(5, 40)
    matrices = {
        name: [panel_scores(z[group], views) for group in groups]
        for name, views in GALLERIES.items()
    }
    same = np.tile(np.eye(40, dtype=bool), (2, 1))
    rows = []
    for fold in range(5):
        for source, training in matrices.items():
            for method in training[fold]:
                negatives = np.concatenate(
                    [scores[method][~same] for i, scores in enumerate(training) if i != fold]
                )
                threshold = cutoff(negatives)
                for gallery, testing in matrices.items():
                    matrix = testing[fold][method]
                    best = matrix == matrix.max(axis=1, keepdims=True)
                    rank = ((best & same).sum(axis=1) / best.sum(axis=1)).mean()
                    accept = matrix >= threshold
                    rows.append(
                        {
                            "gallery": gallery,
                            "calibration": source,
                            "method": method,
                            "fold": fold + 1,
                            "threshold": threshold,
                            "train_false_accepts": int((negatives >= threshold).sum()),
                            "rank1": float(rank),
                            "genuine": int(same.sum()),
                            "impostors": int((~same).sum()),
                            "true_accepts": int((same & accept).sum()),
                            "false_accepts": int((~same & accept).sum()),
                            "tar": float(accept[same].mean()),
                            "far": float(accept[~same].mean()),
                        }
                    )
    return rows


def summarize(rows):
    groups = {}
    for row in rows:
        key = (row["gallery"], row["calibration"], row["method"])
        groups.setdefault(key, []).append(row)
    for (gallery, source, method), group in groups.items():
        if sorted(x["fold"] for x in group) != [1, 2, 3, 4, 5]:
            raise ValueError("Missing or duplicate fold")
        yield {
            "gallery": gallery,
            "calibration": source,
            "method": method,
            **{
                k: sum(r[k] for r in group)
                for k in ("genuine", "impostors", "true_accepts", "false_accepts")
            },
            **{k: float(np.mean([r[k] for r in group])) for k in ("rank1", "tar", "far")},
        }


def run(root, output):
    if any((output / name).exists() for name in ("folds.csv", "summary.csv")):
        raise FileExistsError(output)
    rows = measure(load(root))
    summary = list(summarize(rows))
    output.mkdir(exist_ok=True, parents=True)
    _write(output / "folds.csv", rows)
    _write(output / "summary.csv", summary)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root", type=Path, default=OUTPUT)
    p.add_argument("--output", type=Path, default=Path("face/reviews/manifold/fei_graph"))
    run(**vars(p.parse_args()))
