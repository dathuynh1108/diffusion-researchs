"""Separate the focal owner's photos from the other owners' photos in a walk."""

import argparse
import csv
from pathlib import Path

import numpy as np
import torch

from . import (
    image_bound,
    image_fit_data,
    image_novelty,
    image_novelty_data,
    image_report,
)

METRICS = ("conditional_kl", "stay_kl", "m")
CELLS = ("seen", "focal", "others", "photo")


def _metrics(batch):
    values = image_bound.bounds(batch)[4]
    return np.stack([values[key].numpy() for key in METRICS])


def _swap(focal, others):
    """Recompute the full walk before reading the focal owner's rows."""
    results = []
    for i in range(len(focal)):
        batch = others.copy()
        batch[i] = focal[i]
        results.append(_metrics(batch)[:, i])
    return np.stack(results, axis=1)


def paired(seen, photo):
    """Return [cell, metric, batch, owner, view] in matching order."""
    if seen.ndim != 4 or seen.shape != photo.shape:
        raise ValueError("Expected matched batches of owner and view blocks")
    rows = []
    for a, b in zip(seen, photo, strict=True):
        rows.append((_metrics(a), _swap(b, a), _swap(a, b), _metrics(b)))
    return np.stack(rows, axis=2)


def summarize(values):
    baseline = values[0, 0].mean(axis=(1, 2))
    for key, (kl, stay, m) in zip(CELLS, values, strict=True):
        by_batch = kl.mean(axis=(1, 2))
        yield {
            "cell": key,
            "batches": len(kl),
            "anchors": kl.size,
            "kl4": kl.mean(),
            "median_kl4": np.median(kl),
            "stay_kl4": stay.mean(),
            "m4": m.mean(),
            "greater_than_seen": int((by_batch > baseline).sum()),
        }


def run(archive, pilot, root, out, device):
    if out.exists():
        raise FileExistsError(out)
    images = image_novelty_data.build(archive, pilot)
    rows = []
    for seed in image_report.SEEDS:
        for arm in image_fit_data.ARMS:
            model = image_fit_data._encoder(root / f"seed-{seed}", seed, arm).to(device)
            z = [
                image_novelty.encode(model, images[key], device)
                for key in ("seen", "photo")
            ]
            values = paired(*z)
            rows.extend(dict(seed=seed, arm=arm, **row) for row in summarize(values))
            print("Computed", seed, arm, flush=True)
            del model
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("x", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("archive", "pilot", "root", "out"):
        parser.add_argument("--" + name, type=Path, required=True)
    parser.add_argument("--device", type=torch.device, default="cpu")
    torch.set_num_threads(2)
    run(**vars(parser.parse_args()))
