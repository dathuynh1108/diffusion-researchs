"""Mine impostor identities, then measure score instability on separate views."""

import argparse
import csv
from pathlib import Path

import numpy as np

from . import (
    image_train,
    metric_study,
    quality_loss,
    quality_study,
)
from . import quality_alignment as align


def neighbors(train, k=8):
    centers = align._unit(align._unit(train).mean(axis=1))
    if not 0 < k < len(train):
        raise ValueError("Invalid number of impostors")
    s = centers @ centers.T
    np.fill_diagonal(s, -np.inf)
    return np.argsort(-s, axis=1, kind="stable")[:, :k]


def derivatives(z, pairs):
    """Mean and population variance derivatives w.r.t. a linear map at I."""
    z = align._unit(z)
    n, v, d = z.shape
    if (
        v < 2
        or len(pairs) != n
        or pairs.ndim != 2
        or not pairs.size
        or np.any((pairs < 0) | (pairs >= n) | (pairs == np.arange(n)[:, None]))
    ):
        raise ValueError("Invalid matched views")
    a = np.arange(n).repeat(pairs.shape[1])
    b = pairs.ravel()
    stats = np.zeros(2)
    grad = np.zeros((2, n, v, d))
    for start in range(0, len(a), 128):
        i, j = a[start : start + 128], b[start : start + 128]
        left, right = z[i], z[j]
        scores = left @ right.swapaxes(1, 2)
        residual = scores - scores.mean(axis=(1, 2), keepdims=True)
        stats += (scores.sum(), np.square(residual).sum())
        for g, weight in zip(grad, (np.ones_like(scores), 2 * residual), strict=True):
            np.add.at(g, i, weight @ right)
            np.add.at(g, j, weight.swapaxes(1, 2) @ left)
    grad -= z * (grad * z).sum(axis=-1, keepdims=True)
    count = len(a) * v * v
    return stats / count, z.reshape(-1, d).T @ grad.reshape(2, -1, d) / count


def data(runs, seed):
    with (runs / "quality/models/fit.csv").open() as f:
        (row,) = (r for r in csv.DictReader(f) if int(r["seed"]) == seed)
    tr = runs / f"graph_full/fit/seed-{seed}.npy"
    aux = runs / f"metric/photo/seed-{seed}.npz"
    if image_train.sha(tr) != row["train"] or image_train.sha(aux) != row["photo"]:
        raise ValueError("Training data mismatch")
    with np.load(aux, allow_pickle=False) as f:
        photo = f["photo"]
    train = np.load(tr, allow_pickle=False)
    if train.shape != (1400, 32, 512) or photo.shape != (1400, 8, 512):
        raise ValueError("Expected matching DigiFace training panels")
    return train, photo


def models(runs, seed):
    head = quality_study.head(runs, seed, "graph")
    train, extra = data(runs, seed)
    pairs = neighbors(head.encode(train))
    z = head.encode(extra)
    rank = np.random.default_rng(7888).permutation(len(z))
    shuffled = rank[pairs[np.argsort(rank)]]
    audit = []
    variants = {
        k: quality_study.head(runs, seed, k) for k in ("graph", "neg", "both", "pos")
    }
    for name, ix in (("near", pairs), ("shuffle", shuffled)):
        before, grads = derivatives(z, ix)
        for key, grad in zip(("mean", "variance"), grads, strict=True):
            method = name + "_" + key
            model = quality_loss.merge(head, quality_loss.update(-grad))
            variants[method] = model
            new = align._unit(model.encode(extra))
            values = []
            for i in range(ix.shape[1]):
                s = new @ new[ix[:, i]].swapaxes(1, 2)
                values.append([s.mean(), s.var((1, 2)).mean()])
            after = np.mean(values, axis=0)
            audit.append(
                {
                    "seed": seed,
                    "method": method,
                    "mean_before": before[0],
                    "var_before": before[1],
                    "mean_after": after[0],
                    "var_after": after[1],
                }
            )
    return variants, audit


def run(runs, out):
    rows, fit = [], []
    for seed in (42, 43):
        methods, audit = models(runs, seed)
        fit.extend(audit)
        for panel in ("balanced", "five"):
            (x,) = align._validation(
                runs / "graph_on", runs / "multiview", {seed: None}, panel
            )
            for name, head in methods.items():
                z = align._unit(head.encode(x))
                row = dict(seed=seed, panel=panel, method=name, **align._rates(z))
                print(row, flush=True)
                rows.append(row)
    out.mkdir(parents=True)
    metric_study._save(out / "validation.csv", rows)
    metric_study._save(out / "training.csv", fit)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("runs", "out"):
        parser.add_argument("--" + name, type=Path, required=True)
    run(**vars(parser.parse_args()))
