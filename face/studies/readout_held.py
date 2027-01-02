"""Post hoc sensitivity to held capture slots on screened development owners.

Reuse the strengths selected on all development views. Only the readout and
WCCN are refit, using eight views per transform. No check images are scored.
"""

import argparse
from pathlib import Path

import numpy as np

from . import channel_transfer as ct
from . import image_train, metric_study, readout, readout_dev, readout_features
from .quality_alignment import _unit

STRENGTHS = {
    "muct": {"matched": 100, "channel": 100, "affine": 100, "spatial": 100},
    "fei": {"matched": 10, "channel": 30, "affine": 30, "spatial": 10},
}
HELD = {"muct": tuple(range(5)), "fei": ("ends",)}


def _vectors(block, panel, keep):
    """Slice both kernel axes before computing the trace and the ridge fit."""
    n = block.owners
    ix = np.arange(len(block.y))
    fit = block.train(ix)[:, :, keep].ravel()
    rows = np.r_[fit, block.validation(ix[:, None]).ravel()]
    space = block.space[np.ix_(rows, fit)]
    pool = block.pool[np.ix_(rows, fit)]
    m = len(fit)
    y, u = block.y[rows], block.u[rows]
    shape = (n, 3, len(keep), -1)
    train_u = u[:m].reshape(shape)
    for method, strength in STRENGTHS[panel].items():
        target = y
        if method in ct.PRIMARY:
            target = _unit(y)
        elif method == "spatial":
            delta = readout.fit(space[:m], pool[:m], y[:m], method, views=len(keep))
            target = y - delta.predict(space, pool)
        head = method if method in ct.PRIMARY else "matched"
        model = ct.fit(target[:m].reshape(shape), train_u, head)
        residual = model.residual(target[m:], u[m:])
        vectors = _unit((residual @ model.axes) * model.scale(strength))
        yield method, vectors.reshape(-1, 10, vectors.shape[-1])


def evaluate(block, panel, seed):
    for held in HELD[panel]:
        keep, _, mask = ct.layout(panel, held)
        for method, vectors in _vectors(block, panel, keep):
            scores = ct.pairs(vectors, mask)
            yield {
                "panel": panel,
                "seed": seed,
                "held": held,
                "method": method,
                "strength": STRENGTHS[panel][method],
                "fit": block.owners,
                "validation": len(vectors),
                "genuine": len(vectors) * mask.sum(),
                "impostors": len(vectors) * (len(vectors) - 1) * mask.sum(),
                "log_tar": ct.calibrate(scores)[0],
            }


def summarize(panel, points):
    """Average camera contrasts within each seed before counting wins."""
    values = {(r["seed"], r["held"], r["method"]): r["log_tar"] for r in points}
    for held in (*HELD[panel], "mean"):
        slots = HELD[panel] if held == "mean" else (held,)
        by_seed = {
            method: np.array(
                [[values[s, h, method] for h in slots] for s in image_train.SEEDS]
            ).mean(1)
            for method in STRENGTHS[panel]
        }
        for method, area in by_seed.items():
            delta = by_seed["spatial"] - area
            yield {
                "panel": panel,
                "held": held,
                "method": method,
                "log_tar": area.mean(),
                "spatial_minus": delta.mean(),
                "spatial_wins": int((delta > 0).sum()),
            }


def run(runs, out):
    if out.exists():
        raise FileExistsError(out)
    points, summary = [], []
    for panel in STRENGTHS:
        _, train, val = next(readout_dev.partition(runs, panel))
        rows = []
        for seed in image_train.SEEDS:
            data = readout.Inputs.build(
                *readout_features.load(runs, panel, seed, "dev")
            )
            rows.extend(evaluate(data.block(train, val), panel, seed))
            print(panel, seed, flush=True)
        points.extend(rows)
        summary.extend(summarize(panel, rows))
    out.mkdir(parents=True)
    metric_study._save(out / "points.csv", points)
    metric_study._save(out / "summary.csv", summary)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--runs", type=Path, default=Path("runs"))
    parser.add_argument("--out", type=Path, required=True)
    run(**vars(parser.parse_args()))
