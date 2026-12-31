"""Separate epoch-matched development effects from training-time-matched effects."""

import argparse
import csv
import json
from pathlib import Path

import numpy as np

from .paired_test import METHODS
from .score import SEEDS, results_dir
from .short_attribution import ARMS


def curve(root, method, seed, epochs):
    directory = results_dir(root) / method / f"seed-{seed}"
    tar, times = [], []
    for i in range(1, epochs + 1):
        result = json.loads((directory / f"epoch-{i:04d}.json").read_text(encoding="utf-8"))
        point = result["validation"]["operating_points"][0]
        if result["epoch"] != i or point["target_far"] != 0.001:
            raise ValueError("Unexpected epoch or FAR")
        tar.append(point["val"]["tar"])
        times.append(19200 / result["train"]["images_per_second"])
    return np.cumsum(times), np.array(tar)


def match(curves, start, end):
    # Match all arms within a seed at the A0 epoch completion times.
    grid = curves["A0"][0][start - 1 : end]
    grid = grid[grid <= min(t[-1] for t, _ in curves.values())]
    if len(grid) == 0:
        raise ValueError("No common time budget")
    for m, (time, tar) in curves.items():
        if grid[0] < time[0]:
            raise ValueError("Time grid starts too early")
        latest = np.searchsorted(time, grid, side="right") - 1
        yield {
            "method": m,
            "start": start,
            "end": end,
            "epoch_tar": float(tar[start - 1 : end].mean()),
            "common_times": len(grid),
            "interpolated_tar": float(np.interp(grid, time, tar).mean()),
            "last_completed_tar": float(tar[latest].mean()),
            "total_train_seconds": float(time[-1]),
        }


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--short", type=Path, default=Path("runs/face-full"))
    p.add_argument("--long", type=Path, default=Path("runs/face-long"))
    p.add_argument("--output", type=Path, required=True)
    args = p.parse_args()
    rows = []
    for epochs, methods, root in [(30, ARMS, args.short), (77, METHODS, args.long)]:
        windows = [(3, 10), (11, 30), (3, epochs)]
        if epochs == 77:
            windows.extend([(31, 50), (51, 77), (68, 77)])
        for seed in SEEDS:
            curves = {m: curve(root, m, seed, epochs) for m in methods}
            for start, end in windows:
                for row in match(curves, start, end):
                    rows.append({"epochs": epochs, "seed": seed, **row})
    args.output.parent.mkdir(exist_ok=True, parents=True)
    with args.output.open("x", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


if __name__ == "__main__":
    main()
