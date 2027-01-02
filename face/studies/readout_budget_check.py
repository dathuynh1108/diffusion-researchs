"""Replay locked validation choices and evaluate held people in each target domain."""

import argparse
from collections import defaultdict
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
    readout_features,
    readout_joint,
    readout_pgu,
)
from . import channel_transfer as ct
from .channel_conditions import REPORT, row
from .quality_alignment import _unit

PLAN = REPORT / "budget/dev"
METHODS = (*readout_budget.METHODS, "long", "warm")


def held(runs, panel, seed):
    """Check published cache digests before slicing original held images only."""
    if panel == "pgu":
        ref = PLAN / "pgu-input.csv"
        root = readout_features.folder(runs, "pgu")
        if (root / "audit.csv").read_bytes() != ref.read_bytes():
            raise ValueError("Pgu input differs from frozen audit")
        test = readout_budget.pgu_split()[2]
        return tuple(a[test, 0] for a in readout_pgu.load(runs, seed))
    for subset, name in (("dev", "dev/audit.csv"), ("check", "check/features.csv")):
        path = readout_features.folder(runs, subset) / "audit.csv"
        if path.read_bytes() != (REPORT / "readout" / name).read_bytes():
            raise ValueError("Readout input differs from frozen audit")
    return tuple(a[:, 0] for a in readout_features.load(runs, panel, seed, "check"))


def append_held(block, maps_fit, check):
    """Only append rows. Training columns, order, means and trace stay fixed."""
    x, y = check
    if (
        x.shape[:-1] != y.shape
        or x.ndim != 4
        or x.shape[1] != block.views
        or maps_fit.shape != (block.owners, 3, *x.shape[1:])
    ):
        raise ValueError("Invalid view or feature layout")
    u = x.mean(-1, dtype=float).reshape(-1, x.shape[-2])
    kernel = (
        x.reshape(len(x) * block.views, -1) @ maps_fit.reshape(block.fit_size, -1).T
    )
    return readout.Block(
        block.owners,
        np.vstack((block.y, y.reshape(-1, y.shape[-1]))),
        np.vstack((block.u, u)),
        np.vstack((block.space, kernel)),
        np.vstack((block.pool, u @ block.u[: block.fit_size].T)),
        block.views,
    )


def config(panel, seed, method):
    rec = row(PLAN / "selection.csv", panel=panel, method=method)
    suffix = "-long" if method in ("long", "warm") else ""
    keys = ("method", "rate", "step", "strength", "ridge")
    return row(
        PLAN / f"{panel}{suffix}.csv",
        panel=panel,
        seed=seed,
        **{k: rec[k] for k in keys},
    )


def replay(block, choice):
    """Return held and validation residuals in the original order, before L2."""
    method = choice["method"]
    if method in ("joint", "long", "warm"):
        source = "spatial" if method == "warm" else "affine"
        rate, step = float(choice["rate"]), int(choice["step"])
        _, y = next(readout_joint.trajectory(block, rate, (step,), source))
        return readout_budget.joint_head(block, y)
    ridge = float(choice["ridge"]) or readout.RIDGE
    model, residual, _ = block.adapt(method, ridge=ridge)
    return model, residual


def verify(block, choice, n_val):
    model, residual = replay(block, choice)
    vectors = _unit((residual @ model.axes) * model.scale(float(choice["strength"])))
    v, t = vectors[:n_val], vectors[n_val:]
    expected = [float(choice[k]) for k in ("log_tar", "cut", "strict")]
    actual = ct.calibrate(readout_budget.pairs(v))
    if not np.allclose(expected, actual, atol=1e-8, rtol=0):
        raise ArithmeticError(f"Validation drift for {choice}: {actual}")
    return t


def effects(panel, draws):
    means = {}
    for method in METHODS:
        if len(draws[method]) != len(image_train.SEEDS):
            raise ValueError("Expected a matched set of seeds")
        means[method] = np.mean(draws[method], axis=0)
        yield {"panel": panel, "method": method, **ct.summary(means[method])}
    for method in METHODS:
        if method != "spatial":
            yield {
                "panel": panel,
                "method": "spatial_minus_" + method,
                **ct.summary(means["spatial"] - means[method]),
            }
    yield {
        "panel": panel,
        "method": "warm_minus_long",
        **ct.summary(means["warm"] - means["long"]),
    }


def run(runs, panel, out):
    if out.exists():
        raise FileExistsError(out)
    points, draws = [], defaultdict(list)
    for seed in image_train.SEEDS:
        check = held(runs, panel, seed)
        data, (fit, val) = readout_budget.development(runs, panel, seed)
        block = readout.Inputs.build(*data).block(fit, val)
        block = append_held(block, data[0][fit], check)
        n = len(check[0])
        del data, check
        weights = camera_scores._draws(len(val), n, 2000, 9213, block.views // 2)[1]
        for method in METHODS:
            choice = config(panel, seed, method)
            vectors = verify(block, choice, len(val))
            scores = readout_budget.pairs(vectors)
            measured = ct.measure(
                scores, weights, float(choice["cut"]), float(choice["strict"])
            )
            if abs(measured[0, 0] - ct.calibrate(scores)[0]) > 1e-12:
                raise ArithmeticError("Observed rank integral mismatch")
            draws[method].append(measured)
            k = scores.shape[2]
            points.append(
                {
                    **{k: v for k, v in choice.items() if k != "log_tar"},
                    "val_log_tar": choice["log_tar"],
                    "owners": n,
                    "genuine": n * k,
                    "impostors": n * (n - 1) * k,
                    **dict(zip(ct.MEASURES, measured[:, 0], strict=True)),
                }
            )
            print(panel, seed, method, measured[0, 0], flush=True)
    out.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=out.parent) as tmp:
        stage = Path(tmp)
        metric_study._save(stage / "points.csv", points)
        metric_study._save(stage / "effects.csv", list(effects(panel, draws)))
        stage.rename(out)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--runs", type=Path, default=Path("runs"))
    parser.add_argument("--panel", choices=readout_budget.PANELS, required=True)
    parser.add_argument("--out", type=Path, required=True)
    torch.set_num_threads(2)
    run(**vars(parser.parse_args()))
