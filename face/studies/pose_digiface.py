"""Single-pass DigiFace Part 5 replication of the MUCT flip-augmented metric.

Fit on the first 69 validation owners. Choose a common strength per method
on the other 931, before scoring the 1000 test owners. Bootstrap test owners
only, conditional on all fits, method choices and calibration thresholds.
"""

import argparse
from collections import defaultdict
from pathlib import Path

import numpy as np

from . import (
    image_train,
    image_verify,
    metric_study,
    pose_diffuse,
    pose_parity,
    pose_transfer,
    quality_limit,
    quality_study,
)
from .quality_alignment import _unit

FIT = 69
FIXED = {"raw": "", "wccn": 100, "augmented": 100, "total_aug": 300, "permuted": 100}
TUNE = ("wccn", "augmented")


def _development(val):
    raw, flip = val
    if (
        raw.ndim != 3
        or raw.shape[1] != 8
        or raw.shape != flip.shape
        or len(raw) < FIT + 2
    ):
        raise ValueError("Expected aligned eight-view validation panels")
    # Only the flat view count matters. The two axes do not encode camera labels.
    fit = tuple(x[:FIT].reshape(FIT, 2, 4, x.shape[-1]) for x in val)
    return fit, _unit(raw[FIT:])


def _tuned_heads(fit, choices):
    for name, center, cov in pose_parity.scatters(*fit, False):
        if name in choices:
            for a in choices[name]:
                yield name, a, pose_transfer.head(cov, center, a)


def _validation(val):
    fit, cal = _development(val)
    weights = np.ones((1, len(cal)), dtype=np.int64)
    choices = dict.fromkeys(TUNE, pose_diffuse.GRID)
    for name, a, model in _tuned_heads(fit, choices):
        z = image_verify._panel(model.encode(cal), 8)
        # Only log-TAR uses the negative ranks. Ignore both transferred rates.
        stats = image_verify._measure(z, weights, np.full((1, 2), np.inf))
        yield name, a, stats["log_tar"][0]


def screen(runs):
    areas = defaultdict(list)
    rows = []
    for seed in image_train.SEEDS:
        val = quality_limit.panel_data(runs, seed, "part5")[0]
        for name, a, area in _validation(val):
            areas[name, a].append(area)
            rows.append({"seed": seed, "method": name, "strength": a, "log_tar": area})
        print(f"Calibration seed {seed}", flush=True)
    selected = {}
    for name in TUNE:
        means = {}
        for a in pose_diffuse.GRID:
            values = areas[name, a]
            if len(values) != len(image_train.SEEDS) or not np.isfinite(values).all():
                raise ValueError("Incomplete validation grid")
            means[a] = np.mean(values)
            rows.append(
                {"seed": "mean", "method": name, "strength": a, "log_tar": means[a]}
            )
        selected[name] = max(means, key=lambda a: (means[a], -a))
    for row in rows:
        row["selected"] = int(row["strength"] == selected[row["method"]])
    return rows, selected


def _evaluate(val, test, selected, draws):
    fit, cal = _development(val)
    check = _unit(test)
    measured = {}

    def measure(model):
        return quality_study.measure(model.encode(cal), model.encode(check), draws)

    for name, model in pose_transfer.heads(*fit, False):
        if name in FIXED:
            measured[name] = measure(model)
            yield name, FIXED[name], *measured[name]
    choices = {k: (selected[k],) for k in TUNE if selected[k] != FIXED[k]}
    for name, _, model in _tuned_heads(fit, choices):
        measured[name] = measure(model)
    for name in TUNE:
        yield name + "_tuned", selected[name], *measured[name]


def _effects(areas):
    for lhs, rhs in (
        ("augmented", "wccn"),
        ("augmented", "permuted"),
        ("augmented", "total_aug"),
        ("augmented", "raw"),
        ("wccn", "raw"),
        ("augmented_tuned", "wccn_tuned"),
        ("augmented_tuned", "raw"),
        ("augmented_tuned", "augmented"),
        ("wccn_tuned", "wccn"),
    ):
        delta = np.stack(areas[lhs]) - np.stack(areas[rhs])
        yield {
            **quality_study.contrast(f"{lhs}-{rhs}", delta.mean(axis=0)),
            "positive": int((delta[:, 0] > 0).sum()),
            "min_seed": delta[:, 0].min(),
            "max_seed": delta[:, 0].max(),
        }


def run(runs: Path, out: Path):
    if out.exists():
        raise FileExistsError(out)
    validation, selected = screen(runs)
    out.mkdir(parents=True)
    metric_study._save(out / "validation.csv", validation)
    print(f"Locked strengths {selected}", flush=True)
    draws = image_verify._draws(1000 - FIT, 1000, 1000, quality_study.RNG["part5"], 8)
    rows, areas = [], defaultdict(list)
    for seed in image_train.SEEDS:
        val, (test, _) = quality_limit.panel_data(runs, seed, "part5")
        for name, a, point, area in _evaluate(val, test, selected, draws):
            rows.append(
                {
                    "seed": seed,
                    "method": name,
                    "strength": a,
                    **point,
                    "log_tar_lo": "",
                    "log_tar_hi": "",
                }
            )
            areas[name].append(area)
        print(f"Test seed {seed}", flush=True)
    for name, samples in areas.items():
        group = [r for r in rows if r["method"] == name]
        if len(samples) != len(image_train.SEEDS):
            raise ValueError("Incomplete test grid")
        mean = dict(group[0], seed="mean")
        for key in mean:
            if key == "log_tar" or key.startswith(("tar_", "far_", "roc_")):
                mean[key] = np.mean([r[key] for r in group])
            elif key.startswith("threshold_"):
                mean[key] = ""
        mean["log_tar_lo"], mean["log_tar_hi"] = np.quantile(
            np.mean(samples, axis=0)[1:], (0.025, 0.975)
        )
        rows.append(mean)
    metric_study._save(out / "scores.csv", rows)
    metric_study._save(out / "effects.csv", list(_effects(areas)))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--runs", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    run(**vars(parser.parse_args()))
