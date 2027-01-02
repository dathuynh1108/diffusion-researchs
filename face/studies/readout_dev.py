"""Select WCCN strength on development owners and test split sensitivity."""

import argparse
from pathlib import Path

import numpy as np

from . import (
    channel_addback,
    channel_screen,
    image_train,
    metric_study,
    readout,
    readout_features,
)
from . import channel_transfer as ct
from .quality_alignment import _unit


def partition(runs, panel):
    parts = channel_screen.screen(runs, panel)[0]
    dev = np.concatenate(ct.split(panel)[:2])
    train, val = (np.flatnonzero(np.isin(dev, ids)) for ids in parts[:2])
    yield 0, train, val
    yield from channel_addback._splits(panel, parts)


def scores(block, panel, seed, split, methods):
    mask = ct.layout(panel, None)[2]
    for method in methods:
        model, residual, _ = block.adapt(method)
        projected = residual @ model.axes
        for strength in ct.GRID:
            vectors = _unit(projected * model.scale(strength))
            area, cut, strict = ct.calibrate(ct.pairs(vectors, mask))
            yield {
                "panel": panel,
                "seed": seed,
                "split": split,
                "method": method,
                "strength": strength,
                "log_tar": area,
                "cut": cut,
                "strict": strict,
            }


def select(rows):
    scores = np.array([r["log_tar"] for r in rows]).reshape(len(image_train.SEEDS), -1)
    if [r["strength"] for r in rows] != list(ct.GRID) * len(image_train.SEEDS):
        raise ValueError("Incomplete selection grid")
    return ct.GRID[scores.mean(0).argmax()]


def summarize(panel, rows):
    baseline = [r for r in rows if r["split"] == 0]
    best = {
        m: select([r for r in baseline if r["method"] == m]) for m in readout.METHODS
    }
    chosen = [r for r in rows if r["strength"] == best[r["method"]]]
    common = [r for r in rows if r["strength"] == best["mixed"]]
    summary = []
    for policy, data in (("selected", chosen), ("common", common)):
        by_method = {}
        for method in best:
            measures = np.array([r["log_tar"] for r in data if r["method"] == method])
            by_method[method] = measures.reshape(len(image_train.SEEDS), -1).mean(0)
        for method, a in by_method.items():
            diff = by_method["mixed"][1:] - a[1:]
            summary.append(
                {
                    "panel": panel,
                    "policy": policy,
                    "method": method,
                    "strength": best[method if policy == "selected" else "mixed"],
                    "original": a[0],
                    "resplit_mean": a[1:].mean(),
                    "mixed_minus": diff.mean(),
                    "median": np.median(diff),
                    "mixed_wins": int((diff > 0).sum()),
                    "resplits": len(diff),
                }
            )
    return baseline, chosen, summary


def run(runs, out):
    if out.exists():
        raise FileExistsError(out)
    grid, points, summary = [], [], []
    for panel in ("muct", "fei"):
        rows = []
        for seed in image_train.SEEDS:
            data = readout.Inputs.build(*readout_features.load(runs, panel, seed))
            for i, train, val in partition(runs, panel):
                rows.extend(
                    scores(data.block(train, val), panel, seed, i, readout.METHODS)
                )
            print(panel, seed, flush=True)
        g, p, s = summarize(panel, rows)
        for r in s:
            print(
                panel,
                r["policy"],
                r["method"],
                r["strength"],
                *[
                    round(r[k] * 100, 3)
                    for k in ("original", "resplit_mean", "mixed_minus")
                ],
                r["mixed_wins"],
                flush=True,
            )
        grid.extend(g)
        points.extend(p)
        summary.extend(s)
    out.mkdir(parents=True)
    for name, records in (("grid", grid), ("points", points), ("summary", summary)):
        metric_study._save(out / f"{name}.csv", records)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--runs", type=Path, default=Path("runs"))
    parser.add_argument("--out", type=Path, required=True)
    run(**vars(parser.parse_args()))
