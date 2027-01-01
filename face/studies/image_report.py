"""Aggregate the frozen DigiFace image study from ordered embedding exports.

The extractor is responsible for epoch 77, disjoint splits and identical owner
and image order across all arms. Arrays alone cannot authenticate that order.
Rates and differences are fractions. Intervals condition on the trained seeds.
"""

import argparse
import csv
from itertools import product
from pathlib import Path

import numpy as np

from . import image_verify

ARMS = ("A0", "Move", "U", "Cut", "A5v2")
SEEDS = (42, 43, 44, 45)
ORDER = ("A0", "Cut", "U")
PAIRS = (
    ("Move", "A0"),
    ("Move", "Cut"),
    ("Move", "U"),
    ("Move", "A5v2"),
    ("U", "A0"),
    ("Cut", "A0"),
    ("A5v2", "A0"),
)
METRICS = (
    "tar_1000",
    "far_1000",
    "roc_1000",
    "threshold_1000",
    "tar_10000",
    "far_10000",
    "roc_10000",
    "threshold_10000",
    "log_tar",
)
DRAW_SEED = 7811
DRAWS = 1000
SHAPE = (1000, 10, 512)
FIVE_SHAPE = (2000, 5, 512)


def _stack(results):
    """Align methods as [seed, metric, point followed by paired draws]."""
    if set(results) != set(product(SEEDS, ARMS)):
        raise ValueError("Expected all four seeds and five study arms")
    grouped = {}
    length = None
    for arm in ARMS:
        rows = []
        for seed in SEEDS:
            scores = results[seed, arm]
            if set(scores) != set(METRICS):
                raise ValueError(
                    f"Missing or unexpected verification metric for {seed} {arm}"
                )
            row = np.stack([scores[k] for k in METRICS])
            if length is None:
                length = row.shape[-1]
            if (
                row.shape != (len(METRICS), length)
                or length < 2
                or not np.isfinite(row).all()
            ):
                raise ValueError(f"Invalid or unpaired draws for {seed} {arm}")
            rows.append(row)
        grouped[arm] = np.stack(rows)
    return grouped


def _estimates(rows):
    # Average within the same draw, never across marginal CI endpoints.
    for seed, values in zip((*SEEDS, "mean"), (*rows, rows.mean(axis=0)), strict=True):
        low, high = np.quantile(values[:, 1:], (0.025, 0.975), axis=1)
        yield (
            seed,
            dict(zip(METRICS, zip(values[:, 0], low, high, strict=True), strict=True)),
        )


def _decisions(means, reps):
    """Apply the predeclared fixed sequence only at the planned draw count."""
    stopped = False
    for step, control in enumerate(ORDER, 1):
        tar = means["Move", control, "tar_1000"]
        roc = means["Move", control, "roc_1000"]
        # Suppress roundoff in differences of exact integer-count rates.
        checks = {
            "gain_at_least_0_003": round(tar["delta"], 14) >= 0.003,
            "positive_lower_bound": round(tar["ci95_low"], 14) > 0,
            "at_least_three_positive": tar["positive_seeds"] >= 3,
            "positive_roc_gain": round(roc["delta"], 14) > 0,
        }
        if reps != DRAWS:
            status = "exploratory"
        elif stopped:
            status = "stopped"
        elif all(checks.values()):
            status = "pass"
        else:
            status = "fail"
            stopped = True
        yield {
            "step": step,
            "method": "Move",
            "control": control,
            "reps": reps,
            "tar_1000_delta": tar["delta"],
            "ci95_low": tar["ci95_low"],
            "ci95_high": tar["ci95_high"],
            "positive_seeds": tar["positive_seeds"],
            "roc_1000_delta": roc["delta"],
            **checks,
            "status": status,
        }


def summaries(results):
    """Return metrics, paired contrasts and ordered decisions for results[seed,arm].

    Values are unmodified image_verify.summarize dictionaries. Signs count
    positive, zero and negative point differences across the four training seeds.
    """
    grouped = _stack(results)
    reps = grouped["Move"].shape[-1] - 1
    context = {"reps": reps, "bootstrap_seed": DRAW_SEED}
    metrics, contrasts, means = [], [], {}
    for method, rows in grouped.items():
        for seed, estimates in _estimates(rows):
            row = {"method": method, "seed": seed, **context}
            for key, (value, low, high) in estimates.items():
                row[key] = value
                row[key + "_ci95_low"] = low
                row[key + "_ci95_high"] = high
            metrics.append(row)
    for method, control in PAIRS:
        delta = grouped[method] - grouped[control]
        for seed, estimates in _estimates(delta):
            for k, (key, (value, low, high)) in enumerate(estimates.items()):
                points = delta[:, k, 0]
                row = {
                    "method": method,
                    "control": control,
                    "seed": seed,
                    **context,
                    "metric": key,
                    "delta": value,
                    "ci95_low": low,
                    "ci95_high": high,
                    "positive_seeds": int((points > 0).sum())
                    if seed == "mean"
                    else None,
                    "zero_seeds": int((points == 0).sum()) if seed == "mean" else None,
                    "negative_seeds": int((points < 0).sum())
                    if seed == "mean"
                    else None,
                }
                contrasts.append(row)
                if seed == "mean":
                    means[method, control, key] = row
    return metrics, contrasts, list(_decisions(means, reps))


def _score(path, reps, five=False):
    shape = FIVE_SHAPE if five else SHAPE
    # This scope releases both large arrays before the next export is opened.
    with np.load(path, allow_pickle=False) as archive:
        if sorted(archive.files) != ["test", "val"]:
            raise ValueError(f"Expected only val and test in {path}")
        val, test = archive["val"], archive["test"]
        if any(x.shape != shape or x.dtype.kind != "f" for x in (val, test)):
            raise ValueError(f"Expected floating embeddings of shape {shape} in {path}")
    return image_verify.summarize(val, test, reps=reps, seed=DRAW_SEED, views=shape[1])


def run(root: Path, out: Path, reps=1000, five=False):
    """Require the complete study and write only aggregate CSV tables."""
    if out.exists():
        raise FileExistsError(out)
    if not isinstance(reps, (int, np.integer)) or reps < 1:
        raise ValueError("Expected at least one bootstrap draw")
    paths = {
        (s, arm): root / f"seed-{s}" / f"{arm}.npz" for s, arm in product(SEEDS, ARMS)
    }
    for path in paths.values():
        if not path.is_file():
            raise FileNotFoundError(path)
    tables = summaries({key: _score(path, reps, five) for key, path in paths.items()})
    out.mkdir(parents=True, exist_ok=False)
    for name, table in zip(("metrics", "contrasts", "decisions"), tables, strict=True):
        with (out / f"{name}.csv").open("x", newline="", encoding="utf-8") as stream:
            writer = csv.DictWriter(
                stream, fieldnames=list(table[0]), lineterminator="\n"
            )
            writer.writeheader()
            writer.writerows(table)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--reps", type=int, default=DRAWS)
    parser.add_argument("--five", action="store_true")
    run(**vars(parser.parse_args()))


if __name__ == "__main__":
    main()
