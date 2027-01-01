"""Compare alignment corrections using calibration-only parameter selection.

Each method gets its own pooled calibration thresholds. Conditional intervals
resample check owners only, keeping those thresholds and all parameters fixed.
All scores are evaluated as written, without clipping to the cosine range.
"""

import argparse
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from ..reviews.teacher_study.analysis import cluster_ci, compact_eval
from . import (
    camera_scores,
    camera_study,
    image_train,
    metric_cfp,
    quality_alignment,
    quality_cfp_alignment,
    quality_fusion,
)

ADDITIVE = (0, 0.25, 0.5, 1, 2, 4)
GRIDS = {"add_min": ADDITIVE, "add_product": ADDITIVE, "power": (0, 0.5, 1, 1.5, 2)}
REFERENCE = "inverse"


@dataclass(frozen=True)
class Pairs:
    cosine: np.ndarray
    score_mean: np.ndarray
    minimum: np.ndarray
    product: np.ndarray

    @classmethod
    def build(cls, panels, rotations, left, right):
        xs = quality_alignment._panels(panels)
        n, _, d = xs[0].shape
        if rotations.shape != (len(xs), d, d) or not np.allclose(
            rotations.swapaxes(1, 2) @ rotations, np.eye(d), atol=1e-6, rtol=0
        ):
            raise ValueError("Expected orthogonal maps in encoder order")
        c, r = quality_fusion.consensus(xs, rotations)

        def dot(x):
            a = x[:, left].transpose(1, 0, 2)
            b = x[:, right].transpose(1, 2, 0)
            return (a[:, None] @ b).reshape(-1, n, n)

        a = r[:, left, 0].T[:, None, :, None]
        b = r[:, right, 0].T[None, :, None, :]
        return cls(
            dot(c / r),
            sum(dot(quality_alignment._unit(x)) for x in xs) / len(xs),
            np.minimum(a, b).reshape(-1, n, n),
            (a * b).reshape(-1, n, n),
        )

    def score(self, method, parameter=None):
        if method == "aligned":
            return self.cosine
        if method == "score_mean":
            return self.score_mean
        if method == REFERENCE:
            # Dot of C/R² vectors, equivalently aligned cosine divided by R1 R2.
            return self.cosine / self.product
        if method == "score_mean_over_product2":
            return self.score_mean / self.product**2
        if method == "add_min":
            return self.cosine + parameter * (1 - self.minimum)
        if method in ("add_product", "add_tau"):
            return self.cosine + parameter * (1 - self.product)
        if method == "power":
            return self.cosine / self.product**parameter
        raise ValueError("Unknown calibration method")


def select(cal):
    """Break exact ties by the smallest coefficient, using no check images."""
    params = {
        "aligned": None,
        "score_mean": None,
        REFERENCE: None,
        "score_mean_over_product2": None,
        "add_tau": compact_eval.cutoff(cal.cosine, 1000),
    }
    grid = []
    for name, options in GRIDS.items():
        rates = [
            float(compact_eval.summarize(cal.score(name, p))["log_tar"][0])
            for p in options
        ]
        best = int(np.argmax(rates))
        params[name] = options[best]
        for i, value in enumerate(options):
            grid.append(
                {
                    "method": name,
                    "parameter": value,
                    "cal_log_tar": rates[i],
                    "selected": int(i == best),
                }
            )
    return params, grid


def verify(cal, check, *, seed, reps=2000):
    params, grid = select(cal)
    slots, n, _ = check.cosine.shape
    weights, _ = cluster_ci._owner_weights(n, reps, seed)
    genuine, impostors = slots * n, slots * n * (n - 1)
    rows, samples = [], {}
    for name, value in params.items():
        a = cal.score(name, value)
        cuts = {f"threshold_{d}": compact_eval.cutoff(a, d) for d in (1000, 10000)}
        b = check.score(name, value)
        draws = compact_eval.summarize(b, reps=reps, seed=seed)
        draws.update(quality_cfp_alignment._transfer(b, cuts, weights))
        samples[name] = draws
        row = {
            "method": name,
            "parameter": value if value is not None else "",
            "cal_log_tar": compact_eval.summarize(a)["log_tar"][0],
            "genuine": genuine,
            "impostors": impostors,
            **cuts,
            **{key: values[0] for key, values in draws.items()},
        }
        for d in (1000, 10000):
            row[f"fixed_tp_{d}"] = round(row[f"fixed_tar_{d}"] * genuine)
            row[f"fixed_fa_{d}"] = round(row[f"fixed_fmr_{d}"] * impostors)
        rows.append(row)
    effects = [
        {
            "lhs": name,
            "rhs": REFERENCE,
            "draws": reps,
            "seed": seed,
            **quality_cfp_alignment._intervals(values, samples[REFERENCE]),
        }
        for name, values in samples.items()
        if name != REFERENCE
    ]
    return grid, rows, effects


def _muct(runs):
    splits = [
        camera_scores.split(
            camera_study._panel("a0", s, runs / "graph_full", runs / "multiview")
        )
        for s in image_train.SEEDS
    ]
    maps = np.load(runs / "quality/maps/raw.npy", allow_pickle=False)
    return tuple(
        Pairs.build(
            [x.reshape(len(x), 10, -1) for x in xs], maps, slice(5), slice(5, 10)
        )
        for xs in zip(*splits, strict=True)
    )


def _cfp(lfw, cfp):
    rotation, _ = quality_cfp_alignment._rotation(metric_cfp.training(lfw))
    maps = np.stack((np.eye(len(rotation)), rotation))
    panels = metric_cfp.load(cfp)
    a, b = panels["cnn"], panels["vit"]
    if a.z.shape != b.z.shape or not np.array_equal(a.yaw, b.yaw):
        raise ValueError("Mismatched CFP row metadata")
    splits = [np.split(z, 3) for z in (a.z, b.z)]
    return tuple(
        Pairs.build([x[i] for x in splits], maps, slice(10, 14), slice(10))
        for i in (0, 2)
    )


def run(runs: Path, lfw: Path, cfp: Path, out: Path):
    if out.exists():
        raise FileExistsError(out)
    tables = {"selection": [], "scores": [], "effects": []}
    for dataset, seed, inputs in (
        ("muct", 7843, _muct(runs)),
        ("cfp", 7513, _cfp(lfw, cfp)),
    ):
        for name, rows in zip(tables, verify(*inputs, seed=seed), strict=True):
            tables[name].extend({"dataset": dataset, **row} for row in rows)
    for name, rows in tables.items():
        metric_cfp.write(out / f"{name}.csv", rows)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for flag in ("runs", "lfw", "cfp", "out"):
        parser.add_argument("--" + flag, required=True, type=Path)
    run(**vars(parser.parse_args()))
