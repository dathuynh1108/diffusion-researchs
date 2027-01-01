"""Paired late-switch comparisons after a shared epoch-30 A5v2 checkpoint.

A5v2 continues the original run. A3 removes the conditional term and A0
switches to ArcFace only. Both switch arms come from the late exports.
All changes are fractions, conditional on the four trained seeds. The
extractor must preserve owner order and verify the common training history.
"""

import argparse
import csv
from itertools import product
from pathlib import Path

import numpy as np

from . import image_report

ARMS = ("A5v2", "A3", "A0")
PAIRS = (("A5v2", "A3"), ("A3", "A0"), ("A5v2", "A0"))
MARGIN = 0.003


def _decision(method, control, denom, tar, roc):
    """Separate a strict calibrated interval check from a ROC point check."""
    # Remove subtraction noise at exact count boundaries, as in image_report.
    change, low, high = (
        round(float(tar[k]), 14) for k in ("delta", "ci95_low", "ci95_high")
    )
    matched = round(float(roc["delta"]), 14)
    gain = change >= MARGIN and low > 0 and tar["positive_seeds"] >= 3 and matched > 0
    loss = change <= -MARGIN and high < 0 and tar["negative_seeds"] >= 3 and matched < 0
    ci_inside = roc_inside = equivalence = None
    if denom == 1000:
        ci_inside = -MARGIN < low and high < MARGIN
        roc_inside = abs(matched) < MARGIN
        equivalence = "inside" if ci_inside and roc_inside else "not_shown"
    status = "unresolved"
    if gain:
        status = "gain"
    elif loss:
        status = "loss"
    elif equivalence == "inside":
        status = "inside"
    return {
        "status": status,
        "method": method,
        "control": control,
        "denom": denom,
        "primary": (method, control) == PAIRS[0] and denom == 1000,
        "margin": MARGIN,
        "tar_delta": tar["delta"],
        "ci95_low": tar["ci95_low"],
        "ci95_high": tar["ci95_high"],
        "positive_seeds": tar["positive_seeds"],
        "negative_seeds": tar["negative_seeds"],
        "roc_delta": roc["delta"],
        "cal_ci_inside": ci_inside,
        "roc_point_inside": roc_inside,
        "equivalence": equivalence,
        "meaningful_gain": gain,
        "meaningful_loss": loss,
    }


def summaries(results):
    """Return arm metrics, paired contrasts and decisions from results[seed,arm]."""
    seeds, keys = image_report.SEEDS, image_report.METRICS
    if set(results) != set(product(seeds, ARMS)):
        raise ValueError("Expected all four seeds and three late-study arms")
    grouped = {}
    for arm in ARMS:
        by_seed = []
        for seed in seeds:
            curves = results[seed, arm]
            if set(curves) != set(keys):
                raise ValueError(f"Missing or unexpected metric for {arm} seed {seed}")
            data = np.stack([curves[k] for k in keys])
            if (
                data.shape != (len(keys), image_report.DRAWS + 1)
                or not np.isfinite(data).all()
            ):
                raise ValueError(f"Invalid paired draws for {arm} seed {seed}")
            by_seed.append(data)
        grouped[arm] = np.stack(by_seed)

    context = {"reps": image_report.DRAWS, "bootstrap_seed": image_report.DRAW_SEED}
    metrics, contrasts, decisions = [], [], []
    for method, rows in grouped.items():
        for seed, estimates in image_report._estimates(rows):
            row = {
                "method": method,
                "seed": seed,
                "source": "original" if method == "A5v2" else "late",
                **context,
            }
            for name, (point, low, high) in estimates.items():
                row[name] = point
                row[name + "_ci95_low"] = low
                row[name + "_ci95_high"] = high
            metrics.append(row)

    for method, control in PAIRS:
        differences = grouped[method] - grouped[control]
        means = {}
        for seed, estimates in image_report._estimates(differences):
            for i, (name, (point, low, high)) in enumerate(estimates.items()):
                points = differences[:, i, 0]
                row = {
                    "method": method,
                    "control": control,
                    "seed": seed,
                    **context,
                    "metric": name,
                    "delta": point,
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
                    means[name] = row
        for denom in (1000, 10000):
            decisions.append(
                _decision(
                    method, control, denom, means[f"tar_{denom}"], means[f"roc_{denom}"]
                )
            )
    return metrics, contrasts, decisions


def run(embeddings: Path, late: Path, out: Path, five=False):
    """Score one export at a time, using the original owner resampling scheme."""
    if out.exists():
        raise FileExistsError(out)
    if embeddings.resolve() == late.resolve():
        raise ValueError(
            "Original and late exports must come from separate directories"
        )
    paths = {
        (seed, arm): (embeddings if arm == "A5v2" else late)
        / f"seed-{seed}"
        / f"{arm}.npz"
        for seed, arm in product(image_report.SEEDS, ARMS)
    }
    for path in paths.values():
        if not path.is_file():
            raise FileNotFoundError(path)
    tables = summaries(
        {
            key: image_report._score(path, image_report.DRAWS, five)
            for key, path in paths.items()
        }
    )
    out.mkdir(parents=True, exist_ok=False)
    for name, table in zip(("metrics", "contrasts", "decisions"), tables, strict=True):
        with (out / f"{name}.csv").open("x", encoding="utf-8", newline="") as stream:
            writer = csv.DictWriter(
                stream, fieldnames=list(table[0]), lineterminator="\n"
            )
            writer.writeheader()
            writer.writerows(table)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--embeddings", type=Path, required=True)
    parser.add_argument("--late", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--five", action="store_true")
    run(**vars(parser.parse_args()))


if __name__ == "__main__":
    main()
