"""Replay the existing balanced Part 5 panel and encode only its horizontal flips."""

import argparse
import copy
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import torch

from . import (
    balanced_extract,
    balanced_study,
    image_fit_data,
    image_train,
    metric_encode,
    metric_study,
)


def _check(cpu, pixels, vectors):
    errors = {}
    for name in ("val", "test"):
        replay = metric_encode._check(cpu, pixels[name], vectors[name])
        for key, value in replay.items():
            errors[key] = max(errors.get(key, 0), value)
    return errors


@torch.inference_mode()
def run(original, work, archive, primary, pilot, out, device):
    """Publish paired hashes after all four seeds pass both CPU replay checks."""
    if out.exists():
        raise FileExistsError(out)
    pixels = balanced_extract.build(archive, primary, pilot, part5=True)
    reflected = {
        name: np.flip(images, axis=-2).copy() for name, images in pixels.items()
    }
    rows = []
    out.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=out.parent, prefix=out.name + "-") as temp:
        stage = Path(temp)
        for seed in image_train.SEEDS:
            folder = original / "results" / f"seed-{seed}"
            val, test = balanced_study._panel(original, work, seed, sample="part5")
            cpu = image_fit_data._encoder(folder, seed, "A0").eval()
            before = _check(cpu, pixels, {"val": val, "test": test})
            model = copy.deepcopy(cpu).to(device)
            arrays = {
                name: metric_encode._encode(model, images, device)
                for name, images in reflected.items()
            }
            after = _check(cpu, reflected, arrays)
            path = stage / f"seed-{seed}-flip.npz"
            np.savez(path, **arrays)
            row = {
                "seed": seed,
                "images": (val.size + test.size) // 512,
                "checked": 32,
                "checkpoint": image_train.sha(folder / "A0" / "final.pt"),
                "vectors": image_train.sha(work / "part5" / f"seed-{seed}.npz"),
                "flipped": image_train.sha(path),
                **{key: max(before[key], after[key]) for key in before},
            }
            rows.append(row)
            print(seed, "original", before, "flipped", after, flush=True)
        metric_study._save(stage / "audit.csv", rows)
        stage.rename(out)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("original", "work", "archive", "primary", "pilot", "out"):
        parser.add_argument("--" + key, type=Path, required=True)
    parser.add_argument("--device", type=torch.device, default="mps")
    torch.set_num_threads(2)
    run(**vars(parser.parse_args()))


if __name__ == "__main__":
    main()
