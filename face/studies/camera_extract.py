"""Re-encode the same aligned MUCT images with the four frozen DigiFace A0 models."""

import argparse
import copy
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import torch

from . import image_fit_data, image_train, metric_encode, metric_study


def checked(root, name):
    record = json.loads((root / "metadata.json").read_text(encoding="utf-8"))
    path = root / (name + ".npy")
    if image_train.sha(path) != record[name]["file_sha256"]:
        raise ValueError("Input cache changed")
    array = np.load(path, allow_pickle=False)
    if array.shape[:3] != (record["complete_people"], 2, 5):
        raise ValueError("Invalid camera layout")
    return array


@torch.inference_mode()
def run(original, data, out, device):
    if out.exists():
        raise FileExistsError(out)
    images = checked(data, "crops")
    pixels = images.reshape(len(images), 10, 112, 112, 3)
    rows = []
    out.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=out.parent) as tmp:
        stage = Path(tmp)
        for seed in image_train.SEEDS:
            source = original / "results" / f"seed-{seed}"
            cpu = image_fit_data._encoder(source, seed, "A0").eval()
            model = copy.deepcopy(cpu).to(device)
            vectors = metric_encode._encode(model, pixels, device)
            errors = metric_encode._check(cpu, pixels, vectors)
            output = stage / f"seed-{seed}.npy"
            np.save(output, vectors.reshape(len(images), 2, 5, 512), allow_pickle=False)
            rows.append(
                {
                    "seed": seed,
                    "images": 10 * len(images),
                    "checked": 8,
                    "checkpoint": image_train.sha(source / "A0" / "final.pt"),
                    "vectors": image_train.sha(output),
                    **errors,
                }
            )
            print(seed, errors, flush=True)
        metric_study._save(stage / "audit.csv", rows)
        stage.rename(out)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("original", "data", "out"):
        parser.add_argument("--" + key, type=Path, required=True)
    parser.add_argument("--device", type=torch.device, default="mps")
    torch.set_num_threads(2)
    run(**vars(parser.parse_args()))
