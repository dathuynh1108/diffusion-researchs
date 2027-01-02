"""Paired verification on the eight fixed 16-owner adaptation subsets.

Each fit keeps its own validation cutoffs. The paired intervals resample held
owners only, averaging all four seeds and all eight subsets in each draw.
"""

import argparse
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import torch

from . import (
    camera_scores,
    image_train,
    metric_study,
    readout,
    readout_budget,
    readout_size,
)
from . import channel_transfer as ct
from .channel_conditions import REPORT, row
from .quality_alignment import _unit

SIZE = 16
REPS = 2000


def evaluate(block, n_val, weights, panel, seed, repeat):
    """The block holds fitting rows followed by validation then held originals."""
    if block.owners != SIZE:
        raise ValueError("Expected the fixed 16-owner subset")
    for method in readout_size.METHODS:
        info = {
            "panel": panel,
            "seed": seed,
            "repeat": repeat,
            "size": SIZE,
            "method": method,
            "ridge": readout_size.RIDGE,
            "strength": readout_size.STRENGTH,
        }
        expected = row(REPORT / "budget/size/points.csv", **info)
        model, residual, _ = block.adapt(method, ridge=readout_size.RIDGE)
        z = _unit((residual @ model.axes) * model.scale(readout_size.STRENGTH))
        val, held = z[:n_val], z[n_val:]
        if len(held) != weights.shape[1]:
            raise ValueError("Held row count differs from paired draws")
        area, cut, strict = ct.calibrate(readout_budget.pairs(val))
        if not np.isclose(area, float(expected["log_tar"]), atol=1e-10, rtol=0):
            raise ValueError(
                f"Validation replay drift for {panel} {seed} {repeat} {method}"
            )
        scores = readout_budget.pairs(held)
        measured = ct.measure(scores, weights, cut, strict)
        n, _, k = scores.shape
        yield (
            {
                **info,
                "val_log_tar": area,
                "cut": cut,
                "strict": strict,
                "owners": n,
                "genuine": n * k,
                "impostors": n * (n - 1) * k,
                **dict(zip(ct.MEASURES, measured[:, 0], strict=True)),
            },
            measured,
        )


def effects(panel, draws):
    """Input per method is [subset, encoder, measure, bootstrap draw]."""
    shape = (readout_size.REPEATS, len(image_train.SEEDS), len(ct.MEASURES), REPS + 1)
    means = {}
    for method in readout_size.METHODS:
        x = draws[method]
        if x.shape != shape or not np.isfinite(x).all():
            raise ValueError("Missing or invalid paired draws")
        means[method] = x.mean(axis=1)
    series = {
        f"spatial_minus_{name}": means["spatial"] - values
        for name, values in means.items()
        if name != "spatial"
    }
    for method, values in (means | series).items():
        observed = values[:, ct.MEASURES.index("log_tar"), 0]
        yield {
            "panel": panel,
            "size": SIZE,
            "method": method,
            "repeats": readout_size.REPEATS,
            "log_tar_min": observed.min(),
            "log_tar_max": observed.max(),
            "spatial_wins": int((observed > 0).sum()) if method in series else "",
            **ct.summary(values.mean(axis=0)),
        }


def panel_scores(runs, panel):
    from .readout_budget_check import append_held, held

    points = []
    shape = (readout_size.REPEATS, len(image_train.SEEDS), len(ct.MEASURES), REPS + 1)
    draws = {method: np.full(shape, np.nan) for method in readout_size.METHODS}
    for index, seed in enumerate(image_train.SEEDS):
        data, (fit, val) = readout_budget.development(runs, panel, seed)
        inputs = readout.Inputs.build(*data)
        check = held(runs, panel, seed)
        n, views = check[0].shape[:2]
        if index == 0:
            owners = fit.copy(), val.copy()
            weights = camera_scores._draws(len(val), n, REPS, 9213, views // 2)[1]
        elif not (np.array_equal(fit, owners[0]) and np.array_equal(val, owners[1])):
            raise ValueError("Development order differs across seeds")
        for repeat, size, subset in readout_size.subsets(fit):
            if size != SIZE:
                continue
            block = append_held(inputs.block(subset, val), data[0][subset], check)
            for record, values in evaluate(
                block, len(val), weights, panel, seed, repeat
            ):
                draws[record["method"]][repeat, index] = values
                points.append(record)
        del data, inputs, check, block
        print(panel, seed, len(points), flush=True)
    return points, list(effects(panel, draws))


def run(runs, out):
    if out.exists():
        raise FileExistsError(out)
    points, summary = [], []
    for panel in readout_budget.PANELS:
        rows, stats = panel_scores(runs, panel)
        points.extend(rows)
        summary.extend(stats)
    out.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=out.parent) as temp:
        stage = Path(temp)
        metric_study._save(stage / "points.csv", points)
        metric_study._save(stage / "effects.csv", summary)
        stage.rename(out)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--runs", type=Path, default=Path("runs"))
    parser.add_argument(
        "--out", type=Path, default=Path("runs/quality/budget-size-check")
    )
    torch.set_num_threads(1)
    run(**vars(parser.parse_args()))
