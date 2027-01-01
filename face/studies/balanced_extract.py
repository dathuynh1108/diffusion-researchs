"""Encode eight balanced views per owner in DigiFace part 4 or part 5."""

import argparse
import copy
import hashlib
import zipfile
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import torch

from ..data import SIZE
from . import (
    image_fit_data,
    image_novelty_data,
    image_panel,
    image_train,
    metric_encode,
    metric_panel,
    metric_study,
)
from .prepare_eval import pilot_inventory

SEED = 7844
PART5_SEED = 7846
VIEWS = 8


def _part5(primary, pilot):
    previous = metric_panel._subjects()
    remaining = set(metric_panel.VAL_POOL) - set(previous["val"])
    groups = {
        "val": previous["val"],
        "test": sorted(remaining.union(metric_panel.TEST_POOL)),
    }
    if any(len(group) != image_panel.PER_SPLIT for group in groups.values()):
        raise ValueError("Unexpected part-5 group size")
    _, seen = pilot_inventory(pilot)
    for data in metric_panel.load_panel(primary).values():
        for rgb in data.cache:
            digest = hashlib.sha256(rgb).digest()
            if digest in seen:
                raise ValueError("Duplicate metric or pilot RGB image")
            seen.add(digest)
    return groups, remaining, seen


def _slots(directory, rng):
    used = set()
    if directory is not None:
        used = {int(p.stem) for p in directory.glob("*.png")}
        if len(used) != image_panel.VIEWS or not used <= set(range(72)):
            raise ValueError("Unexpected original image indices")
    for block in range(4):
        pool = sorted(set(range(18 * block, 18 * (block + 1))) - used)
        yield from rng.choice(pool, 2, replace=False)


def build(archive, primary, pilot, *, part5=False):
    """Keep val then test in one RNG stream, preserving each within-block draw."""
    rng = np.random.default_rng(PART5_SEED if part5 else SEED)
    size, sha = (
        (metric_panel.ARCHIVE_SIZE, metric_panel.SHA256)
        if part5
        else (metric_panel.PRIMARY_SIZE, metric_panel.PRIMARY_SHA256)
    )
    arrays = {}
    with archive.open("rb") as stream:
        if (
            archive.stat().st_size != size
            or hashlib.file_digest(stream, "sha256").hexdigest() != sha
        ):
            raise ValueError("DigiFace archive size or SHA-256 mismatch")
        if part5:
            groups, remaining, seen = _part5(primary, pilot)
        else:
            groups, remaining = image_panel._subjects(), set()
            _, seen = metric_panel._inventory(pilot, primary)
        stream.seek(0)
        with zipfile.ZipFile(stream) as source:
            for name in ("val", "test"):
                output = np.empty(
                    (image_panel.PER_SPLIT, VIEWS, SIZE, SIZE, 3), np.uint8
                )
                for row, subject in enumerate(groups[name]):
                    folder = (
                        None if subject in remaining else primary / name / str(subject)
                    )
                    for col, slot in enumerate(_slots(folder, rng)):
                        rgb = image_novelty_data._unused(source, subject, slot)
                        digest = hashlib.sha256(rgb).digest()
                        if digest in seen:
                            raise ValueError("Duplicate balanced RGB image")
                        seen.add(digest)
                        output[row, col] = rgb
                arrays[name] = output
                print(
                    f"Verified {name}: {len(output)} x {VIEWS} unused images",
                    flush=True,
                )
    return arrays


@torch.inference_mode()
def run(original, archive, primary, pilot, out, device, part5=False):
    if out.exists():
        raise FileExistsError(out)
    pixels = build(archive, primary, pilot, part5=part5)
    rows = []
    out.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=out.parent, prefix=".balanced-") as tmp:
        stage = Path(tmp)
        for seed in image_train.SEEDS:
            folder = original / "results" / f"seed-{seed}"
            cpu = image_fit_data._encoder(folder, seed, "A0").eval()
            model = copy.deepcopy(cpu).to(device)
            arrays, errors = {}, {}
            for name, images in pixels.items():
                z = metric_encode._encode(model, images, device)
                for key, value in metric_encode._check(cpu, images, z).items():
                    errors[key] = max(errors.get(key, 0), value)
                arrays[name] = z
            path = stage / f"seed-{seed}.npz"
            np.savez(path, **arrays)
            rows.append(
                {
                    "seed": seed,
                    "images": 2 * image_panel.PER_SPLIT * VIEWS,
                    "checked": 16,
                    "checkpoint": image_train.sha(folder / "A0" / "final.pt"),
                    "vectors": image_train.sha(path),
                    **errors,
                }
            )
            print(seed, errors, flush=True)
        metric_study._save(stage / "audit.csv", rows)
        stage.rename(out)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("original", "archive", "primary", "pilot", "out"):
        parser.add_argument("--" + name, type=Path, required=True)
    parser.add_argument(
        "--part5", action="store_true", help="Use the metric panel as --primary"
    )
    parser.add_argument("--device", type=torch.device, default="mps")
    torch.set_num_threads(2)
    run(**vars(parser.parse_args()))


if __name__ == "__main__":
    main()
