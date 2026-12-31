"""Post-hoc contrasts for the 30-epoch panel on the previously scored 500+500 cohort.

Every checkpoint is scored at its final epoch. Each paired bootstrap draw
recalibrates each model. Simultaneous TAR bands cover the 12 contrasts
within each FAR separately. The equal-budget test ROC point is descriptive only.
"""

import argparse
import csv
from pathlib import Path

import numpy as np
import torch

from ..artifacts import inference_model
from ..evaluate import extract
from .paired_test import _calibrate, _paired_draws, _split, _test_rates
from .score import SEEDS, SHORT_EPOCHS, checked_snapshot, fresh_splits, panel, require

ARMS = tuple(f"A{i}" for i in range(8))
PAIRS = tuple((m, "A0") for m in ARMS[1:]) + (
    ("A3", "A2"),
    ("A5", "A3"),
    ("A5", "A4"),
    ("A6", "A5"),
    ("A7", "A1"),
)
TARGETS = np.array([1e-3, 1e-4])


def score(args):
    checkpoints = panel(args.root, ARMS, SEEDS, SHORT_EPOCHS, short=True)
    datasets = fresh_splits(args.data)
    splits = {name: _split(ds.labels) for name, ds in datasets.items()}
    val, test = splits["val"], splits["test"]
    samples = _paired_draws(val, test, 1000, 101)
    results = {}
    for label, seed, epoch, path, run in checkpoints:
        method = run["config"]["experiment"]
        require(label == "S" + method[1:], "Unexpected short schedule label")
        model = inference_model(checked_snapshot(path, run, epoch)).to(args.device)
        vectors = {}
        for name, ds in datasets.items():
            vectors[name], y = extract(model, ds, args.device, run["config"]["eval"]["batch_size"])
            require(y.tolist() == ds.labels, "Unexpected embedding order")
        del model
        boundaries = _calibrate(vectors["val"], val, samples, TARGETS)
        results[method, seed] = _test_rates(vectors["test"], test, samples, boundaries, TARGETS)
        del vectors
        print(f"Scored {method}, seed {seed} ({len(results)}/{len(checkpoints)})", flush=True)
    return results


def simultaneous_radii(rates):
    """95th percentile of the largest absolute centered TAR change within each draw.

    Each rate array has axes (training seed, draw, FAR, metric). Average seed
    differences before centering on the observed panel at draw zero. The maximum
    uses the same resampled identities across all 12 contrasts at each FAR.
    """
    paired = np.stack([(rates[m] - rates[ref]).mean(axis=0)[:, :, 0] for m, ref in PAIRS])
    maxima = np.abs(paired[:, 1:] - paired[:, :1]).max(axis=0)
    return np.quantile(maxima, 0.95, axis=0)


def summaries(results):
    """Make all contrasts inside each shared bootstrap draw before taking quantiles."""
    per_seed = []
    rates = {}
    ranking = {}
    for method in ARMS:
        rates[method] = np.stack([results[method, s][0] for s in SEEDS])
        ranking[method] = np.array([[p["tar"] for p in results[method, s][1]] for s in SEEDS])
        for i, seed in enumerate(SEEDS):
            for j, target in enumerate(TARGETS):
                diagnostic = results[method, seed][1][j]
                per_seed.append(
                    {
                        "method": method,
                        "seed": seed,
                        "epoch": SHORT_EPOCHS,
                        "target_far": target,
                        "test_tar": rates[method][i, 0, j, 0],
                        "test_far": rates[method][i, 0, j, 1],
                        "budget_tar": ranking[method][i, j],
                        "budget_false_accepts": diagnostic["false_accepts"],
                    }
                )
    comparisons = []
    radii = simultaneous_radii(rates)
    for name, control in PAIRS:
        paired = rates[name] - rates[control]
        draws = paired.mean(axis=0)
        for j, target in enumerate(TARGETS):
            row = {
                "method": name,
                "control": control,
                "target_far": target,
                "draws": len(draws) - 1,
            }
            for k, metric in enumerate(("tar", "far")):
                low, high = np.quantile(draws[1:, j, k], [0.025, 0.975])
                row[f"delta_{metric}"] = draws[0, j, k]
                row[f"delta_{metric}_ci95_low"] = low
                row[f"delta_{metric}_ci95_high"] = high
                for i, seed in enumerate(SEEDS):
                    row[f"delta_{metric}_{seed}"] = paired[i, 0, j, k]
            budget = ranking[name][:, j] - ranking[control][:, j]
            row["delta_budget_tar"] = budget.mean()
            for i, seed in enumerate(SEEDS):
                row[f"delta_budget_tar_{seed}"] = budget[i]
            row["delta_tar_simultaneous95_low"] = row["delta_tar"] - radii[j]
            row["delta_tar_simultaneous95_high"] = row["delta_tar"] + radii[j]
            comparisons.append(row)
    return per_seed, comparisons


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path("runs/face-full"))
    parser.add_argument("--data", type=Path, default=Path("data/face-long-eval-v1"))
    parser.add_argument("--device", type=torch.device, default=torch.device("cuda"))
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.output.exists():
        raise FileExistsError(args.output)
    rows, paired = summaries(score(args))
    args.output.mkdir(parents=True, exist_ok=False)
    for name, values in (("per_seed", rows), ("contrasts", paired)):
        with (args.output / f"{name}.csv").open("x", encoding="utf-8", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=list(values[0]), lineterminator="\n")
            writer.writeheader()
            writer.writerows(values)


if __name__ == "__main__":
    main()
