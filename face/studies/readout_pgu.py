"""Cache frozen A0 maps and affine outputs for labeled Pgu-Face adaptation.

Axes are owner, original/flip/zoom, then the four ordered session views.
No fitting, owner split, or verification is performed here.
"""

import argparse
import copy
import hashlib
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import torch
from PIL import Image

from . import image_fit_data, image_train, metric_study, readout_check, readout_features
from .channel_conditions import REPORT, row

OWNERS = 206


def variants(pixels):
    """Apply pose_augment's pixel operations directly to four-view owners."""
    if pixels.dtype != np.uint8 or pixels.shape[1:] != (4, 112, 112, 3):
        raise ValueError("Expected four ordered RGB crops per owner")
    zoom = np.empty_like(pixels, order="C")
    for i, j in np.ndindex(pixels.shape[:2]):
        center = Image.fromarray(pixels[i, j, 3:109, 3:109])
        zoom[i, j] = center.resize((112, 112), Image.Resampling.BILINEAR)
    return np.stack((pixels, pixels[:, :, :, ::-1], zoom), axis=1)


def _checkpoint(seed):
    return row(REPORT / "layers/audit.csv", panel="muct", seed=seed)["checkpoint"]


def _relative(actual, expected):
    a, b = (x.reshape(len(x), -1).astype(float) for x in (actual, expected))
    norm = np.linalg.norm(b, axis=1)
    if not np.all(norm > 0):
        raise ValueError("Invalid CPU readout reference")
    error = float(np.max(np.linalg.norm(a - b, axis=1) / norm))
    if not np.isfinite(error) or error > 1e-4:
        raise ValueError("Pgu-Face CPU replay drift")
    return error


def _cache_one(runs, pixels, seed, device, dest):
    source = runs / f"graph_full/results/seed-{seed}"
    checkpoint = image_train.sha(source / "A0/final.pt")
    if checkpoint != _checkpoint(seed):
        raise ValueError("A0 checkpoint drift")
    cpu = image_fit_data._encoder(source, seed, "A0").eval()
    model = copy.deepcopy(cpu).to(device)
    x, y = readout_features.extract(model, pixels, device)
    # Both sessions and all three transforms, from opposite ends of the stream.
    slots = np.arange(len(pixels) * 12).reshape(-1, 3, 4)
    ix = np.r_[slots[0, :, :2].ravel(), slots[-1, :, 2:].ravel()]
    sample = pixels.reshape(-1, 112, 112, 3)[ix]
    xc, yc = readout_features.extract(cpu, sample, torch.device("cpu"))
    mx = _relative(x.reshape(-1, 512, 49)[ix], xc)
    my = _relative(y.reshape(-1, 512)[ix], yc)
    path = dest / f"pgu-{seed}.npz"
    with path.open("xb") as stream:
        path.chmod(0o600)
        np.savez(stream, x=x, y=y)
    return {
        "panel": "pgu",
        "seed": seed,
        "device": str(device),
        "owners": len(pixels),
        "images": y.size // 512,
        "cpu_images": yc.size // 512,
        "map_relative_l2": mx,
        "affine_relative_l2": my,
        "checkpoint": checkpoint,
        "pgu_sha256": image_train.sha(readout_check.PLAN / "pgu.json"),
        "pixels_sha256": hashlib.sha256(pixels).hexdigest(),
        "sha256": image_train.sha(path),
    }


def load(runs, seed):
    root = readout_features.folder(runs, "pgu")
    path = root / f"pgu-{seed}.npz"
    ref = row(root / "audit.csv", panel="pgu", seed=seed)
    if (
        ref["checkpoint"] != _checkpoint(seed)
        or ref["pgu_sha256"] != image_train.sha(readout_check.PLAN / "pgu.json")
        or ref["sha256"] != image_train.sha(path)
    ):
        raise ValueError("Pgu-Face readout cache drift")
    with np.load(path, allow_pickle=False) as data:
        x, y = data["x"], data["y"]
    if (
        y.shape != (OWNERS, 3, 4, 512)
        or x.shape != (*y.shape, 49)
        or x.dtype != np.float32
        or y.dtype != np.float32
        or not np.isfinite(x).all()
        or not np.isfinite(y).all()
    ):
        raise ValueError("Invalid Pgu-Face readout arrays")
    return x, y.astype(float)


def run(runs, device):
    out = readout_features.folder(runs, "pgu")
    if out.exists():
        raise FileExistsError(out)
    pixels = variants(readout_check.external_pixels(runs))
    with TemporaryDirectory(dir=out.parent, prefix=".readout-pgu-") as temp:
        stage = Path(temp)
        audit = []
        for seed in image_train.SEEDS:
            record = _cache_one(runs, pixels, seed, device, stage)
            audit.append(record)
            print(
                seed,
                record["images"],
                record["map_relative_l2"],
                record["affine_relative_l2"],
                flush=True,
            )
        metric_study._save(stage / "audit.csv", audit)
        stage.rename(out)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--runs", type=Path, default=Path("runs"))
    parser.add_argument("--device", type=torch.device, default="mps")
    torch.set_num_threads(2)
    run(**vars(parser.parse_args()))
