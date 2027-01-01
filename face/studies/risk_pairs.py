"""Construct strictly disjoint support/target pairs for the epoch-30 probe."""

import csv
import json
from itertools import combinations
from pathlib import Path

import numpy as np

from . import image_bound, image_train

BATCH = 16
SEEDS = image_train.SEEDS
PANELS = {"main": (1000, 10), "five": (2000, 5), "reserve": (2000, 5)}
SPLITS = {"val": 7821, "test": 7822}
ARMS = ("A0", "A3", "A5v2")
FIELDS = (
    "spread",
    "worst",
    "median",
    "sd",
    "log_p",
    "sd_log_p",
    "mass",
    "reentry",
    "log_kl",
)


def allocation(owners, views, split):
    """Identical layout for all weights and interventions. Drop only the remainder."""
    rng = np.random.default_rng(SPLITS[split])
    chosen = rng.permutation(owners)[: owners // BATCH * BATCH]
    order = np.stack([rng.permutation(views) for _ in chosen])
    return chosen[:, None], order


def partitions(views):
    for i, j in combinations(range(views), 2):
        keep = [v for v in range(views) if v != i and v != j]
        yield i, j, keep


def _units(z):
    x = z.astype(np.float64)
    norms = np.linalg.norm(x, axis=-1, keepdims=True)
    if not np.allclose(norms, 1, rtol=0, atol=1e-6):
        raise ValueError("Expected unit embeddings")
    return x / norms


def features(z):
    """Accept only the remaining views. Never form a graph with a target view."""
    x = _units(z)
    n, k, dim = x.shape
    if n % BATCH or k < 3:
        raise ValueError("Expected complete batches and at least three support views")
    i, j = np.triu_indices(k, 1)
    scores = (x @ x.swapaxes(1, 2))[:, i, j]
    summary = []
    for block in x.reshape(-1, BATCH, k, dim):
        part = image_bound.bounds(block)[4]
        log_p = part["p"].log().numpy()
        summary.append(
            np.column_stack(
                (
                    log_p.mean(1),
                    log_p.std(1),
                    part["mass_nll"].mean(1).numpy(),
                    part["reentry_share"].mean(1).numpy(),
                    np.log(part["conditional_kl"].mean(1).numpy() + 1e-15),
                )
            )
        )
    result = np.column_stack(
        (
            1 - scores.mean(1),
            1 - scores.min(1),
            1 - np.median(scores, 1),
            scores.std(1),
            np.vstack(summary),
        )
    )
    if not np.isfinite(result).all():
        raise ValueError("Nonfinite support feature")
    return result


def design(z, indices):
    ordered = z[indices]
    return np.stack(
        [features(ordered[:, keep]) for _, _, keep in partitions(z.shape[1])]
    )


def targets(z, indices, cutoff, accepted):
    """True means a rejected genuine pair. Cross-check before dropping owners."""
    x = _units(z)
    scores = x @ x.swapaxes(1, 2)
    i, j = np.triu_indices(z.shape[1], 1)
    if int((scores[:, i, j] > cutoff).sum()) != accepted:
        raise ValueError("Pair decisions disagree with the activation study")
    owners, order = indices
    return (scores[owners, order[:, i], order[:, j]] <= cutoff).T


def load(path, split, panel):
    with np.load(path, allow_pickle=False) as f:
        if sorted(f.files) != ["test", "val"]:
            raise ValueError("Expected calibration and test")
        z = f[split]
    if z.dtype != np.float32 or z.shape != (*PANELS[panel], 512):
        raise ValueError("Unexpected panel layout")
    return z


def readouts(root: Path, reports: Path, panel, seed):
    folder = root / panel / f"seed-{seed}"
    record = json.loads((folder / "provenance.json").read_text(encoding="utf-8"))
    with (reports / panel / "counts.csv").open(encoding="utf-8", newline="") as f:
        rows = [
            r
            for r in csv.DictReader(f)
            if r["seed"] == str(seed)
            and r["denom"] == "1000"
            and r["source"] == "on"
            and r["method"] in ARMS
        ]
    if len(rows) != len(ARMS) or {r["method"] for r in rows} != set(ARMS):
        raise ValueError("Missing or duplicate reference counts")
    labels = {split: {} for split in SPLITS}
    for row in rows:
        arm = row["method"]
        path = folder / f"{arm}.npz"
        if record["protocol"] != panel or record["embeddings"][arm] != image_train.sha(
            path
        ):
            raise ValueError("Mismatched final embedding export")
        for split, field in (("val", "val_tp"), ("test", "tp")):
            z = load(path, split, panel)
            labels[split][arm] = targets(
                z,
                allocation(*PANELS[panel], split),
                float(row["threshold"]),
                int(row[field]),
            )
    return labels
