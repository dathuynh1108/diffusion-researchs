"""Validate a mixture prediction with equal image marginals on DigiFace."""

import argparse
import csv
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from ..reviews.teacher_study.analysis.compact_head import CompactHead
from . import balanced_scores as bs
from . import image_train, image_verify, metric_study

CONTROLS = ("raw", "lda1", "knn")
METHODS = (
    "graph",
    "wccn",
    *CONTROLS,
    "pca",
    "shuffle",
    "residual",
    "soft_residual",
    "nap",
)
MIXES = (0, 0.25, 0.5, 0.75, bs.CROSS_FRACTION, 1)


def _panel(original, work, seed, sample="balanced"):
    directory = work / sample
    src = directory / f"seed-{seed}.npz"
    with (directory / "audit.csv").open(encoding="utf-8") as f:
        (row,) = (row for row in csv.DictReader(f) if int(row["seed"]) == seed)
    checkpoint = original / "results" / f"seed-{seed}" / "A0" / "final.pt"
    if row["vectors"] != image_train.sha(src) or row["checkpoint"] != image_train.sha(
        checkpoint
    ):
        raise ValueError("Unexpected input vectors or checkpoint")
    return metric_study._load(src, (1000, 1000, 8))


def _point(seed, method, name, result):
    return {
        "seed": seed,
        "method": method,
        "split": name,
        "threshold": result["threshold"][0],
        "fmr": result["fmr"][0],
        **{
            f"{m}_{group}": col[0]
            for m in ("tar", "log")
            for group, col in zip(
                ("same", "cross", "all"),
                (*result[m], bs.mix(result[m], bs.CROSS_FRACTION)),
                strict=True,
            )
        },
    }


def _effects(methods):
    return {
        other: np.stack(methods["graph"]) - np.stack(values)
        for other, values in methods.items()
        if other != "graph"
    }


def _interval(draws):
    return dict(zip(("lo", "hi"), np.quantile(draws[1:], [0.025, 0.975]), strict=True))


def _compare(split, metric, effects):
    control_width = None
    if all(k in effects for k in CONTROLS):
        totals = np.stack(
            [bs.mix(effects[k].mean(0), bs.CROSS_FRACTION) for k in CONTROLS]
        )
        control_width = bs.radius(totals)
    for method, d in effects.items():
        width = bs.radius(d.mean(0))
        for name, samples in (
            ("same", d[:, 0]),
            ("cross", d[:, 1]),
            ("interaction", d[:, 1] - d[:, 0]),
            ("all", bs.mix(d.swapaxes(0, 1), bs.CROSS_FRACTION)),
        ):
            delta = samples.mean(0)
            band = None
            if name == "all" and method in CONTROLS:
                band = control_width
            if method == "wccn" and name in ("same", "cross"):
                band = width
            yield {
                "split": split,
                "metric": metric,
                "right": method,
                "stratum": name,
                "delta": delta[0],
                **_interval(delta),
                "sim_lo": delta[0] - band if band is not None else "",
                "sim_hi": delta[0] + band if band is not None else "",
                "positive": int((samples[:, 0] > 0).sum()),
            }


def _predictions(val, test):
    chosen = val[:, 0]
    width = bs.radius(test)
    for p in MIXES:
        estimate = bs.mix(chosen, p)
        diff = bs.mix(test, p)
        target = diff[0]
        graph = estimate > 0
        yield {
            "p": p,
            "val_delta": estimate,
            "select": "graph" if graph else "wccn",
            "test_delta": target,
            **_interval(diff),
            "sim_lo": target - width,
            "sim_hi": target + width,
            "loss": max(0, -target if graph else target),
        }


def _summary(stage, records):
    comparisons, roots, decisions = [], [], []
    for metric in ("log", "tar"):
        endpoints = {}
        for split in ("val", "test"):
            effects = _effects(records[split][metric])
            comparisons.extend(_compare(split, metric, effects))
            ends = effects["wccn"].mean(0)
            endpoints[split] = ends
            width = bs.radius(ends)
            point, lo, hi = bs.crossing(ends[:, 0], width)
            roots.append(
                {
                    "split": split,
                    "metric": metric,
                    "point": point,
                    "lo": lo,
                    "hi": hi,
                    "radius": width,
                }
            )
        if metric == "log":
            decisions = list(_predictions(**endpoints))
    metric_study._save(stage / "contrasts.csv", comparisons)
    metric_study._save(stage / "crossings.csv", roots)
    metric_study._save(stage / "decisions.csv", decisions)


def run(original, work, out):
    if out.exists():
        raise FileExistsError(out)
    out.parent.mkdir(parents=True, exist_ok=True)
    v, t = image_verify._draws(1000, 1000, 1000, 7845, 8)
    records = {split: {"tar": {}, "log": {}} for split in ("val", "test")}
    points = []
    with TemporaryDirectory(dir=out.parent, prefix=".pairs-") as tmp:
        stage = Path(tmp)
        for seed in image_train.SEEDS:
            arrays = _panel(original, work, seed)
            for method in METHODS:
                if method == "raw":
                    val, test = arrays
                else:
                    head = CompactHead.load(work / "score-a0" / f"{seed}-{method}.npz")
                    val, test = (head.encode(x) for x in arrays)
                calibration = bs.measure(val, v)
                check = bs.measure(test, t, calibration["threshold"])
                for name, scores in (("val", calibration), ("test", check)):
                    for metric, mapping in records[name].items():
                        mapping.setdefault(method, []).append(scores[metric])
                    points.append(_point(seed, method, name, scores))
                print(seed, method, points[-1]["log_all"], flush=True)
        metric_study._save(stage / "points.csv", points)
        _summary(stage, records)
        stage.rename(out)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("original", "work", "out"):
        parser.add_argument("--" + key, type=Path, required=True)
    run(**vars(parser.parse_args()))
