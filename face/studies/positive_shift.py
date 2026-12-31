"""Post-hoc score-scale diagnostic for the fixed five-arm comparison.

Using a different model's cutoff is diagnostic only. Do not use this
counterfactual to select a checkpoint, change calibration, or rank models.
"""

import argparse
import csv
from pathlib import Path

import numpy as np
import torch

from ..artifacts import inference_model
from .positive_eval import EPOCHS, PANEL_SIZES, checkpoints, load_panel
from .residual_check import pairs
from .score import checked_snapshot, read, require


def summarize(genuine, impostors, within, baseline_cut, own_cut, budget):
    base_hits = genuine >= baseline_cut
    hits = genuine >= own_cut
    # Order statistic of the first excluded impostor. No test cut is deployed.
    boundary = len(impostors) - 1 - budget
    tail = float(np.partition(impostors, boundary)[boundary])
    return {
        "genuine_mean": float(genuine.mean()),
        "genuine_p10": float(np.quantile(genuine, 0.10)),
        "genuine_within_mean": float(genuine[within].mean()),
        "genuine_across_mean": float(genuine[~within].mean()),
        "impostor_mean": float(impostors.mean()),
        "impostor_boundary": tail,
        "p10_minus_boundary": float(np.quantile(genuine, 0.10)) - tail,
        "calibrated_threshold": own_cut,
        "at_a0_true_accepts": int(base_hits.sum()),
        "at_a0_false_accepts": int((impostors >= baseline_cut).sum()),
        "at_a0_tar": float(base_hits.mean()),
        "at_a0_far": float((impostors >= baseline_cut).mean()),
        "recalibration_change": int(hits.sum()) - int(base_hits.sum()),
        "calibrated_true_accepts": int(hits.sum()),
        "calibrated_false_accepts": int((impostors >= own_cut).sum()),
        "at_equal_budget_tar": float((genuine > tail).mean()),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path("runs/face-positive77-v1"))
    parser.add_argument("--panel", choices=PANEL_SIZES, required=True)
    parser.add_argument("--seed", type=int, default=43)
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cuda")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.output.exists():
        raise FileExistsError(args.output)
    torch.set_num_threads(2)
    paths, provenance = checkpoints(args.root, args.seed)
    folder = args.root / args.panel
    manifest = read(folder / "metadata.json")
    require(all(manifest[k] == v for k, v in provenance.items()), "Unexpected snapshots")
    with (folder / "metrics.csv").open(encoding="utf-8") as f:
        metrics = {r["method"]: r for r in csv.DictReader(f)}
    base = float(metrics["A0"]["threshold"])
    ds = load_panel(args.panel)["test"]
    output = []
    for method, path, run in paths:
        model = inference_model(checked_snapshot(path, run, EPOCHS)).to(args.device)
        g, imp, same, _ = pairs(model, ds, args.device, PANEL_SIZES[args.panel])
        del model
        r = metrics[method]
        require(r["panel"] == args.panel and int(r["seed"]) == args.seed, "Wrong comparison")
        k = int(float(r["target_far"]) * len(imp))
        info = summarize(g, imp, same, base, float(r["threshold"]), k)
        del imp
        require(
            info["calibrated_true_accepts"] == int(r["true_accepts"])
            and info["calibrated_false_accepts"] == int(r["false_accepts"])
            and abs(info["at_equal_budget_tar"] - float(r["equal_budget_tar"])) < 1e-12,
            "Score diagnostic does not reproduce primary counts",
        )
        output.append({"method": method, "panel": args.panel, "seed": args.seed, **info})
        print(f"Checked {method} scores", flush=True)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("x", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(output[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(output)


if __name__ == "__main__":
    main()
