"""Development-only ablation of the fixed spatial update inside/outside span(F)."""

import argparse
from pathlib import Path

import numpy as np
import torch

from . import channel_transfer as ct
from . import (
    channel_variation,
    image_fit_data,
    image_train,
    metric_study,
    readout,
    readout_dev,
    readout_features,
    readout_fold,
)
from .quality_alignment import _unit


def split_update(f, delta):
    """Project columns of the learned change, without forming a D-by-D matrix."""
    inside = f @ np.linalg.solve(f.T @ f, f.T @ delta)
    return inside, delta - inside


def analyze(block, maps, f, panel, strength):
    model, _, head = block.adapt("spatial")
    x = maps.reshape(len(block.y), -1)
    delta = head.update(maps[: block.owners * 30])
    inside, outside = split_update(f, delta)
    a, b = x @ inside, x @ outside
    total = np.linalg.norm(delta) ** 2
    fixed = model.matrix(strength)
    original = channel_variation.traces(block.validation(block.y), panel)

    def area(values, matrix):
        pairs = ct.pairs(_unit(values @ matrix), ct.layout(panel, None)[2])
        return ct.calibrate(pairs)[0]

    for case, change, energy in (
        ("none", 0.0, 0.0),
        ("inside", a, np.linalg.norm(inside) ** 2 / total),
        ("outside", b, np.linalg.norm(outside) ** 2 / total),
        ("spatial", a + b, 1.0),
    ):
        residual = block.y - change
        replay = ct.fit(block.train(residual), block.train(block.u), "matched")
        v = block.validation(residual) - replay.mu_z

        changed = channel_variation.traces(v, panel)
        yield {
            "case": case,
            "update_fraction": energy,
            "refit": area(v, replay.matrix(strength)),
            "fixed": area(v, fixed),
            **{
                key: 1 - changed[key] / original[key]
                for key in ("between", "within", "condition", "interaction")
            },
        }


def run(runs, out):
    if out.exists():
        raise FileExistsError(out)
    rows = []
    for panel, strength in (("muct", 100), ("fei", 10)):
        _, train, val = next(readout_dev.partition(runs, panel))
        for seed in image_train.SEEDS:
            x, y = readout_features.load(runs, panel, seed)
            block = readout.Inputs.build(x, y).block(train, val)
            maps = np.concatenate(
                (x[train].reshape(-1, 512, 49), x[val, 0].reshape(-1, 512, 49))
            )
            del x
            source = runs / f"graph_full/results/seed-{seed}"
            f, _ = readout_fold.affine(image_fit_data._encoder(source, seed, "A0"))
            for record in analyze(block, maps, f, panel, strength):
                rows.append(
                    {"panel": panel, "seed": seed, "strength": strength, **record}
                )
            del maps
            print(panel, seed, flush=True)
    out.mkdir(parents=True)
    metric_study._save(out / "span.csv", rows)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--runs", type=Path, default=Path("runs"))
    parser.add_argument("--out", type=Path, required=True)
    torch.set_num_threads(2)
    run(**vars(parser.parse_args()))
