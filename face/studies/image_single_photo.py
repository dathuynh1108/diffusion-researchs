"""Change one view or its positive peers on a disjoint training cohort."""

import argparse
import csv
from pathlib import Path

import numpy as np
import torch

from . import (
    image_fit_data,
    image_novelty,
    image_novelty_data,
    image_photo_swap,
    image_report,
)

CELLS = ("none", "one_new", "one_retained", "seven_new", "seven_retained", "all")


def evaluate(seen, photo):
    """Return [cell, metric, owner, slot] where slot indexes the singled-out view.

    one_retained averages the seven unchanged rows when one view is new.
    seven_new averages the seven new rows when one view is unchanged.
    """
    if seen.shape != photo.shape or seen.ndim != 3 or seen.shape[1] < 3:
        raise ValueError("Expected matched views")
    n, k, _ = seen.shape
    baseline = image_photo_swap._metrics(seen)
    full = image_photo_swap._swap(photo, seen)
    result = np.empty((len(CELLS), *baseline.shape), dtype=np.float64)
    result[0], result[-1] = baseline, full
    for i in range(n):
        batch = seen.copy()
        for slot in range(k):
            mask = np.arange(k) != slot
            batch[i] = seen[i]
            batch[i, slot] = photo[i, slot]
            single = image_photo_swap._metrics(batch)[:, i]
            result[1, :, i, slot] = single[:, slot]
            result[2, :, i, slot] = single[:, mask].mean(axis=1)
            batch[i] = photo[i]
            batch[i, slot] = seen[i, slot]
            seven = image_photo_swap._metrics(batch)[:, i]
            result[3, :, i, slot] = seven[:, mask].mean(axis=1)
            result[4, :, i, slot] = seven[:, slot]
    return result


def summarize(values):
    """Compare each observation to the same row or mean of the same peers."""
    base = values[0, 0]
    peers = (base.sum(-1, keepdims=True) - base) / (base.shape[-1] - 1)
    for cell, (kl, stay, mass) in zip(CELLS, values, strict=True):
        reference = peers if cell in ("one_retained", "seven_new") else base
        difference = kl - reference
        yield {
            "cell": cell,
            "batches": len(kl),
            "observations": kl.size,
            "kl4": kl.mean(),
            "median_kl4": np.median(kl),
            "stay_kl4": stay.mean(),
            "m4": mass.mean(),
            "delta": difference.mean(),
            "median_delta": np.median(difference),
            "positive_batches": int((difference.mean((1, 2)) > 0).sum()),
        }


def run(archive, pilot, root, out, device):
    if out.exists():
        raise FileExistsError(out)
    images = image_novelty_data.build(
        archive, pilot, train_offset=image_novelty_data.OWNERS
    )
    del images["identity"]
    rows = []
    for seed in image_report.SEEDS:
        for arm in image_fit_data.ARMS:
            model = image_fit_data._encoder(root / f"seed-{seed}", seed, arm).to(device)
            seen, photo = [
                image_novelty.encode(model, images[key], device)
                for key in ("seen", "photo")
            ]
            values = np.stack(
                [evaluate(a, b) for a, b in zip(seen, photo, strict=True)], axis=2
            )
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
    parser.add_argument("--device", type=torch.device, default="mps")
    torch.set_num_threads(1)
    run(**vars(parser.parse_args()))
