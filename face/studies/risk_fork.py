"""Extract the shared epoch-30 ArcFace fork in activation-study panel order."""

import argparse
import copy
import csv
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import torch

from ..artifacts import inference_model
from . import image_export, image_extract, image_on, image_train
from .image_batches import Resident
from .image_on_extract import PANELS


def _paths(root, panels):
    paths = {}
    for name in PANELS:
        path = panels / ("face-return-eval" if name == "main" else f"face-{name}")
        digest = image_train.sha(path / "manifest.json")
        for seed in image_train.SEEDS:
            source = root / name / f"seed-{seed}" / "provenance.json"
            record = json.loads(source.read_text(encoding="utf-8"))
            if record.get("protocol") != name or record.get("panel_sha256") != digest:
                raise ValueError(f"Panel provenance mismatch for {name}, seed {seed}")
        paths[name] = path
    return paths


def _audit(model, samples, arrays):
    # Direct dataset indexing on CPU bypasses device slicing and NHWC conversion.
    reference = image_export._infer(model, samples)
    measured = np.stack(
        [arrays[k].reshape(-1, 512)[[0, 1, -2, -1]] for k in ("val", "test")]
    )
    errors = image_export._compare(measured, reference)
    if errors["max_l2"] > 1e-3 or errors["max_cosine_abs"] > 1e-3:
        raise ValueError("Fork CPU replay exceeds the 1e-3 tolerance")
    return errors


def _panel(path, name, models, dest, device):
    layout = PANELS[name]
    splits = layout.load_panel(path)
    samples = torch.stack(
        [
            splits[k][i][0]
            for k in ("val", "test")
            for i in (0, 1, len(splits[k]) - 2, len(splits[k]) - 1)
        ]
    )
    # Resident.ordered casts the contiguous RGB slice before permuting it on MPS.
    data = {k: Resident(splits[k], device) for k in ("val", "test")}
    del splits
    dest.mkdir()
    rows = []
    for seed, cpu in models.items():
        model = copy.deepcopy(cpu).to(device) if device.type != "cpu" else cpu
        arrays = {k: image_extract._vectors(model, x, layout) for k, x in data.items()}
        del model
        errors = _audit(cpu, samples, arrays)
        np.savez(dest / f"seed-{seed}.npz", **arrays)
        rows.append(
            dict(
                seed=seed,
                panel=name,
                images=2 * layout.PER_SPLIT * layout.VIEWS,
                checked=len(samples),
                **errors,
            )
        )
        print(f"Checked {name}, seed {seed}, max L2 {errors['max_l2']:.3g}", flush=True)
    return rows


@torch.inference_mode()
def run(root, panels, out, device):
    if out.exists():
        raise FileExistsError(out)
    paths = _paths(root, panels)
    models = {
        seed: inference_model(
            image_on._fork(root / "on" / f"seed-{seed}", seed)
        ).float()
        for seed in image_train.SEEDS
    }
    out.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=out.parent, prefix=".risk-fork-") as temp:
        stage = Path(temp)
        rows = []
        for name, path in paths.items():
            rows.extend(_panel(path, name, models, stage / name, torch.device(device)))
        with (stage / "audit.csv").open("x", encoding="utf-8", newline="") as stream:
            writer = csv.DictWriter(
                stream, fieldnames=list(rows[0]), lineterminator="\n"
            )
            writer.writeheader()
            writer.writerows(rows)
        stage.rename(out)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("root", "panels", "out"):
        parser.add_argument("--" + name, type=Path, required=True)
    parser.add_argument("--device", type=torch.device, default="mps")
    args = parser.parse_args()
    torch.set_num_threads(2)
    run(**vars(args))


if __name__ == "__main__":
    main()
