"""Encode extra training views or the held-out part-5 panel with frozen A0 or U."""

import argparse
import copy
import csv
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import torch

from . import image_export, image_extract, image_fit_data, image_train, metric_views
from .image_batches import _normalize


def _inputs(source, pilot):
    if pilot is not None:
        return {"photo": metric_views.build(source, pilot)}
    from . import metric_panel

    splits = metric_panel.load_panel(source)
    result = {}
    for name, data in splits.items():
        shape = (-1, metric_panel.VIEWS, 112, 112, 3)
        result[name] = np.stack(data.cache).reshape(shape)
    return result


def _encode(model, pixels, device):
    flat = pixels.reshape(-1, 112, 112, 3)
    vectors = []
    for start in range(0, len(flat), 128):
        rgb = torch.from_numpy(flat[start : start + 128]).to(device)
        vectors.append(model(_normalize(rgb)).cpu().numpy())
    z = np.concatenate(vectors)
    if (
        z.shape != (len(flat), 512)
        or z.dtype != np.float32
        or not np.allclose(np.linalg.norm(z, axis=1), 1, rtol=0, atol=1e-6)
    ):
        raise ValueError("Expected one FP32 unit vector per image")
    return z.reshape(*pixels.shape[:2], 512)


def _check(cpu, pixels, vectors):
    # Use a separate CPU conversion for both ends of each image stream.
    indices = [0, 1, 2, 3, -4, -3, -2, -1]
    rows = pixels.reshape(-1, 112, 112, 3)[indices]
    batch = torch.from_numpy(rows.transpose(0, 3, 1, 2).copy()).float()
    reference = image_export._infer(cpu, (batch - 127.5) / 127.5)
    actual = vectors.reshape(-1, 512)[indices].reshape(2, 4, 512)
    errors = image_export._compare(actual, reference)
    if max(errors.values()) > 1e-3:
        raise ValueError("Failed CPU replay at 1e-3")
    return errors


@torch.inference_mode()
def run(root, source, pilot, out, device, supcon=False):
    if supcon and pilot is not None:
        raise ValueError("The extra-view diagnostic only uses A0")
    if out.exists():
        raise FileExistsError(out)
    pixels = _inputs(source, pilot)
    out.parent.mkdir(parents=True, exist_ok=True)
    rows = []
    with TemporaryDirectory(dir=out.parent, prefix=".encode-") as temp:
        stage = Path(temp)
        for seed in image_train.SEEDS:
            folder = root / f"seed-{seed}"
            if supcon:
                cpu = image_extract._models(folder, seed)["U"].eval()
            else:
                cpu = image_fit_data._encoder(folder, seed, "A0").eval()
            model = copy.deepcopy(cpu).to(device)
            arrays = {}
            for name, images in pixels.items():
                z = _encode(model, images, device)
                errors = _check(cpu, images, z)
                rows.append(
                    dict(
                        seed=seed, split=name, images=z.size // 512, checked=8, **errors
                    )
                )
                arrays[name] = z
                print(seed, name, errors, flush=True)
            np.savez(stage / f"seed-{seed}.npz", **arrays)
        with (stage / "audit.csv").open("x", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator="\n")
            writer.writeheader()
            writer.writerows(rows)
        stage.rename(out)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("root", "source", "out"):
        parser.add_argument("--" + key, type=Path, required=True)
    parser.add_argument(
        "--pilot", type=Path, help="Use unused photos from part 1 ZIP instead of part 5"
    )
    parser.add_argument("--supcon", action="store_true")
    parser.add_argument("--device", type=torch.device, default="mps")
    torch.set_num_threads(2)
    run(**vars(parser.parse_args()))


if __name__ == "__main__":
    main()
