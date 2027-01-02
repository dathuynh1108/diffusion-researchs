"""Development-only protection of 30-view training centers before WCCN and L2."""

import argparse
from pathlib import Path

import numpy as np
import torch

from . import channel_transfer as ct
from . import (
    channel_variation,
    image_train,
    metric_study,
    readout,
    readout_dev,
    readout_features,
)
from .quality_alignment import _unit


def protected(space, y, owners, views=10, shuffle=False):
    """Return adjusted affine rows in the order used by readout.Inputs.block.

    Fit rows are owner-major, then original/flip/zoom, then view. Validation
    rows contain original views only. The columns index exactly the fit rows.
    """
    m = owners * 3 * views
    if (
        owners < 1
        or views < 2
        or y.ndim != 2
        or len(y) < m
        or (len(y) - m) % views
        or space.shape != (len(y), m)
        or not np.allclose(space[:m], space[:m].T)
    ):
        raise ValueError("Expected complete owner, transform and view blocks")
    # A averages disjoint groups of 3*views training rows. For C=A X_fit,
    # the projected kernel is X (I - C^T (CC^T)^+ C) X_fit^T.
    order = np.random.default_rng(8177).permutation(m) if shuffle else np.arange(m)
    groups = order.reshape(owners, 3 * views)
    cross = space[:, groups].mean(2)
    gram = cross[:m][groups].mean(1)
    projected = space - (cross @ np.linalg.pinv(gram)) @ cross[:m].T

    # Absolute ridge is fixed by the unprojected kernel in both arms.
    alpha = readout.RIDGE / readout._scale(space[:m], views)
    system = readout._center(readout._center(projected[:m], views).T, views)
    system.flat[:: m + 1] += alpha
    coeff = np.linalg.solve(system, readout._center(y[:m], views))
    return y - projected @ readout._center(coeff, views)


def _variants(block):
    yield "affine", block.y
    m = block.owners * 30
    head = readout.fit(block.space[:m], block.pool[:m], block.y[:m], "spatial")
    yield "spatial", block.y - head.predict(block.space, block.pool)
    yield "protected", protected(block.space, block.y, block.owners)
    yield "shuffle", protected(block.space, block.y, block.owners, shuffle=True)


def evaluate(block, panel, strength):
    original = channel_variation.traces(block.validation(block.y), panel)
    centers = block.train(block.y).mean((1, 2))
    mask = ct.layout(panel, None)[2]
    for name, adjusted in _variants(block):
        train = block.train(adjusted)
        val = block.validation(adjusted)
        changed = channel_variation.traces(val, panel)
        head = ct.fit(train, block.train(block.u), "matched")
        x = _unit(((val - head.mu_z) @ head.axes) * head.scale(strength))
        yield {
            "method": name,
            "log_tar": ct.calibrate(ct.pairs(x, mask))[0],
            "train_center_drift": np.linalg.norm(train.mean((1, 2)) - centers)
            / np.linalg.norm(centers),
            "val_within_removed": 1 - changed["within"] / original["within"],
            "val_between_removed": 1 - changed["between"] / original["between"],
        }


def run(runs, out):
    if out.exists():
        raise FileExistsError(out)
    points, summary = [], []
    for panel, strength in (("muct", 100), ("fei", 10)):
        split, train, val = next(readout_dev.partition(runs, panel))
        records = {}
        for seed in image_train.SEEDS:
            block = readout.Inputs.build(
                *readout_features.load(runs, panel, seed, "dev")
            ).block(train, val)
            for result in evaluate(block, panel, strength):
                points.append(
                    {
                        "panel": panel,
                        "split": split,
                        "seed": seed,
                        "strength": strength,
                        **result,
                    }
                )
                records.setdefault(result["method"], []).append(result)
            print(panel, seed, flush=True)
        for name, rows in records.items():
            delta = np.array(
                [
                    r["log_tar"] - base["log_tar"]
                    for r, base in zip(rows, records["spatial"], strict=True)
                ]
            )
            summary.append(
                {
                    "panel": panel,
                    "method": name,
                    "strength": strength,
                    **{
                        k: np.mean([r[k] for r in rows])
                        for k in rows[0]
                        if k != "method"
                    },
                    "minus_spatial": delta.mean(),
                    "wins_vs_spatial": int((delta > 0).sum()),
                }
            )
    out.mkdir(parents=True)
    metric_study._save(out / "points.csv", points)
    metric_study._save(out / "summary.csv", summary)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--runs", type=Path, default=Path("runs"))
    parser.add_argument("--out", type=Path, required=True)
    torch.set_num_threads(1)
    run(**vars(parser.parse_args()))
