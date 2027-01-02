"""Choose readout and whitening parameters using only labeled development people."""

import argparse
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch

from . import channel_transfer as ct
from . import (
    image_train,
    metric_study,
    readout,
    readout_check,
    readout_dev,
    readout_features,
    readout_joint,
    readout_pgu,
)
from .quality_alignment import _unit

PANELS = ("muct", "fei", "pgu")
RIDGES = tuple(2.0**i for i in range(-3, 9))
RATES = (0.002, 0.01, 0.05)
STEPS = (1, 4, 16, 32)
LONG_RATES = (*RATES, 0.1)
LONG_STEPS = (*STEPS, 64, 128)
STRENGTHS = (0, *ct.GRID)
REGRESSIONS = ("spatial", "output", "pool")
METHODS = (*REGRESSIONS, "joint", "matched", "affine")


def pgu_split():
    """A separate adaptation experiment on the previously used transfer panel."""
    order = np.random.default_rng(9211).permutation(readout_pgu.OWNERS)
    return tuple(np.split(order, [50, 106]))


def development(runs, panel, seed):
    if panel == "pgu":
        fit, val, _ = pgu_split()
        x, y = readout_pgu.load(runs, seed)
        indices = np.r_[fit, val]
        return (x[indices], y[indices]), np.split(np.arange(len(indices)), [len(fit)])
    _, fit, val = next(readout_dev.partition(runs, panel))
    return readout_features.load(runs, panel, seed), (fit, val)


def pairs(x):
    if x.shape[1] == 4:
        return readout_check.cross_session(x)
    if x.shape[1] != 10:
        raise ValueError("Unsupported evaluation layout")
    return ct.pairs(x, np.ones((5, 5), bool))


def joint_head(block, y):
    """Refit the same WCCN on each discriminatively updated readout."""
    model = ct.fit(block.train(y), block.train(block.u), "matched")
    return model, block.validation(y) - model.mu_z


def candidates(block, extended=False):
    if extended:
        for method, source, ridge in (
            ("long", "affine", 0),
            ("warm", "spatial", readout.RIDGE),
        ):
            for rate in LONG_RATES:
                for step, y in readout_joint.trajectory(
                    block, rate, LONG_STEPS, source
                ):
                    yield (method, ridge, rate, step), *joint_head(block, y)
        return
    for method in ("matched", "affine", *REGRESSIONS):
        for ridge in RIDGES if method in REGRESSIONS else (0,):
            model, residual, _ = block.adapt(method, ridge=ridge or readout.RIDGE)
            yield (method, ridge, 0, 0), model, residual
    for rate in RATES:
        for step, y in readout_joint.trajectory(block, rate, STEPS):
            yield ("joint", 0, rate, step), *joint_head(block, y)


def grid(block, panel, seed, extended=False):
    for (method, ridge, rate, step), model, residual in candidates(block, extended):
        z = residual @ model.axes
        for strength in STRENGTHS:
            vectors = _unit(z * model.scale(strength))
            area, cut, strict = ct.calibrate(pairs(vectors))
            yield {
                "panel": panel,
                "seed": seed,
                "method": method,
                "ridge": ridge,
                "rate": rate,
                "step": step,
                "strength": strength,
                "log_tar": area,
                "cut": cut,
                "strict": strict,
            }


def select(panel, rows, extended=False):
    scores = defaultdict(dict)
    for r in rows:
        if r["panel"] != panel or not np.isfinite(r["log_tar"]):
            raise ValueError("Invalid development result")
        key = tuple(r[k] for k in ("method", "ridge", "rate", "step", "strength"))
        if r["seed"] in scores[key]:
            raise ValueError("Duplicate seed for candidate")
        scores[key][r["seed"]] = r["log_tar"]
    if any(set(v) != set(image_train.SEEDS) for v in scores.values()):
        raise ValueError("Incomplete seed group")
    means = {key: np.mean(list(v.values())) for key, v in scores.items()}
    for method in ("long", "warm") if extended else METHODS:
        keys = [k for k in means if k[0] == method]
        expected = 24 if extended else (12 if method in (*REGRESSIONS, "joint") else 1)
        if len(keys) != expected * len(STRENGTHS):
            raise ValueError("Wrong validation budget")
        best = max(sorted(keys), key=means.get)
        _, ridge, rate, step, strength = best
        yield {
            "panel": panel,
            "method": method,
            "candidates": len(keys),
            "ridge": ridge,
            "rate": rate,
            "step": step,
            "strength": strength,
            "log_tar": means[best],
        }


def run(runs, panel, out, extended=False):
    if out.exists():
        raise FileExistsError(out)
    rows = []
    for seed in image_train.SEEDS:
        data, parts = development(runs, panel, seed)
        block = readout.Inputs.build(*data).block(*parts)
        del data
        rows.extend(grid(block, panel, seed, extended))
        print(panel, seed, len(rows), flush=True)
    selected = list(select(panel, rows, extended))
    out.mkdir(parents=True)
    metric_study._save(out / "grid.csv", rows)
    metric_study._save(out / "selection.csv", selected)
    for r in selected:
        print(r, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--runs", type=Path, default=Path("runs"))
    parser.add_argument("--panel", choices=PANELS, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--extended", action="store_true")
    torch.set_num_threads(2)
    run(**vars(parser.parse_args()))
