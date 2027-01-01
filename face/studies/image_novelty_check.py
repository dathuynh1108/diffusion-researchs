"""Check the development of the photo gap, class geometry and device agreement."""

import argparse
import csv
import hashlib
from pathlib import Path

import numpy as np
import torch

from ..artifacts import inference_model
from . import (
    image_fit_data,
    image_late,
    image_novelty,
    image_novelty_data,
    image_report,
    image_train,
    prepare_eval,
)


def checkpoints(root, late, seed):
    """Use the original A5v2 trajectory including its two ArcFace epochs."""
    primary, switched = root / f"seed-{seed}", late / f"seed-{seed}"
    fork, _ = image_late._fork(primary, switched, seed)
    prefix = image_late._read(primary / "prefix")
    if (
        prefix["epoch"] != 2
        or prefix["history"] != fork["history"][:2]
        or prefix["config"]["experiment"] != "A0"
        or prefix["fingerprints"] != fork["fingerprints"]
    ):
        raise ValueError("Unmatched warmup")
    return {
        2: inference_model(prefix),
        image_train.FORK_EPOCH: inference_model(fork),
        77: image_fit_data._encoder(primary, seed, "A5v2"),
    }


def geometry(z):
    """Average pairwise class-distance normalized variance over all identities."""
    x = z.astype(np.float64).reshape(-1, *z.shape[-2:])
    means = x.mean(axis=1)
    variance = np.square(x - means[:, None]).sum(2).mean(1)
    i, j = np.triu_indices(len(means), k=1)
    gram = means @ means.T
    distance = gram[i, i] + gram[j, j] - 2 * gram[i, j]
    if (distance <= 0).any():
        raise ValueError("Coincident centers")
    cdnv = ((variance[i] + variance[j]) / (2 * distance)).mean()
    return {"within_variance": variance.mean(), "cdnv": cdnv}


def mirror_hits(photo, pilot):
    """A supplemental check against all decoded pilot pixels including test."""
    _, pixels = prepare_eval.pilot_inventory(pilot)
    return sum(
        hashlib.sha256(np.ascontiguousarray(x[:, ::-1])).digest() in pixels
        for x in photo.reshape(-1, 112, 112, 3)
    )


def replay(model, images, other):
    reference = image_novelty.encode(model, images, "cpu")
    x, y = reference.astype(float), other.astype(float)
    ref, batches = image_novelty.summarize(reference)
    observed, second = image_novelty.summarize(other)
    return {
        "images": int(np.prod(x.shape[:3])),
        "max_l2": np.linalg.norm(x - y, axis=-1).max(),
        "max_abs_kl4_batch": np.abs(batches - second).max(),
        "max_relative_kl4_batch": np.abs(second / batches - 1).max(),
        "cpu_kl4": ref["kl4"],
        "device_kl4": observed["kl4"],
    }


def run(archive, pilot, root, late, out, device):
    if out.exists():
        raise FileExistsError(out)
    pixels = image_novelty_data.build(archive, pilot)
    repeats = mirror_hits(pixels["photo"], pilot)
    rows, checks = [], []
    for seed in image_report.SEEDS:
        for epoch, model in checkpoints(root, late, seed).items():
            model.to(device)
            for key in image_novelty.GROUPS:
                z = image_novelty.encode(model, pixels[key], device)
                metrics, _ = image_novelty.summarize(z)
                rows.append(
                    dict(
                        seed=seed,
                        epoch=epoch,
                        group=key,
                        batches=len(z),
                        **metrics,
                        **geometry(z),
                    )
                )
                if seed == 42 and epoch == 77:
                    result = replay(model.cpu(), pixels[key], z)
                    checks.append(
                        dict(
                            seed=seed,
                            arm="A5v2",
                            epoch=epoch,
                            group=key,
                            device=str(device),
                            photo_mirrors_in_pilot=repeats,
                            **result,
                        )
                    )
                    model.to(device)
            print("Computed", seed, epoch, flush=True)
        del model
    out.mkdir(parents=True, exist_ok=False)
    for name, table in (("history", rows), ("replay", checks)):
        with (out / f"{name}.csv").open("x", encoding="utf-8", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=list(table[0]), lineterminator="\n")
            writer.writeheader()
            writer.writerows(table)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("archive", "pilot", "root", "late", "out"):
        parser.add_argument("--" + name, type=Path, required=True)
    parser.add_argument("--device", type=torch.device, default="mps")
    torch.set_num_threads(4)
    run(**vars(parser.parse_args()))
