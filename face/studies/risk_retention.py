"""Test heterogeneity in retention on both matched photo cohorts."""

import argparse
import csv
from pathlib import Path

import numpy as np
import torch

from . import image_fit_data, image_novelty, image_novelty_data, image_train


def inputs(archive, pilot, root, device):
    for group in (1, 2):
        rgb = image_novelty_data.build(
            archive, pilot, train_offset=(group - 1) * image_novelty_data.OWNERS
        )
        del rgb["identity"]
        for seed in image_train.SEEDS:
            for arm in image_fit_data.ARMS:
                model = image_fit_data._encoder(root / f"seed-{seed}", seed, arm).to(
                    device
                )
                arrays = [
                    image_novelty.encode(model, rgb[k], device)
                    for k in ("seen", "photo")
                ]
                del model
                yield group, seed, arm, arrays
        del rgb


def summarize(batches):
    from .risk_kernel import measure

    results = [measure(block) for block in batches]
    values = {k: np.stack([r[k] for r in results]) for k in results[0]}
    row = {k: float(x.mean()) for k, x in values.items()}
    for k in ("kl4", "flat_kl4"):
        row["median_" + k] = float(np.median(values[k]))
    row["max_abs_flat_stay"] = float(np.abs(values["flat_stay"]).max())
    if row["max_abs_flat_stay"] > 1e-12:
        raise ArithmeticError("Flat stay law must equal the teacher")
    return row, np.stack([values[k].mean((1, 2)) for k in ("kl4", "flat_kl4")])


def compare(group, seed, arm, arrays):
    a, b = map(summarize, arrays)
    orig, flat = b[1] - a[1]
    if orig.mean() <= 0:
        raise ValueError("Expected a positive raw gap for the retained ratio")
    return {
        "cohort": group,
        "seed": seed,
        "arm": arm,
        "batches": len(orig),
        "reduced_batches": int((flat < orig).sum()),
        "gap": orig.mean(),
        "flat_gap": flat.mean(),
        "retained": flat.mean() / orig.mean(),
        **{f"seen_{k}": v for k, v in a[0].items()},
        **{f"photo_{k}": v for k, v in b[0].items()},
    }


def run(archive, pilot, root, device, out):
    if out.exists():
        raise FileExistsError(out)
    rows = []
    for group, seed, arm, arrays in inputs(archive, pilot, root, device):
        rows.append(compare(group, seed, arm, arrays))
        print("Measured", group, seed, arm, flush=True)
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("x", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for field in ("archive", "pilot", "root", "out"):
        parser.add_argument("--" + field, type=Path, required=True)
    parser.add_argument("--device", type=torch.device, default="mps")
    torch.set_num_threads(1)
    run(**vars(parser.parse_args()))
