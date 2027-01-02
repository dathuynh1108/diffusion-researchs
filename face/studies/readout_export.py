"""Export seed-42 spatial verifiers for local research.

Each TorchScript model maps aligned RGB float32 [N,3,112,112] in [-1,1]
to unit [N,512] embeddings. The validation thresholds stay in the audit CSV.
"""

import argparse
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import torch

from . import image_fit_data, image_train, metric_study, pose_export, readout_fold
from .channel_conditions import REPORT, row
from .image_batches import _normalize

SEED = 42


def _head(root, panel, checkpoint):
    source = row(REPORT / "layers/audit.csv", panel=panel, seed=SEED)
    if checkpoint != source["checkpoint"]:
        raise ValueError("A0 checkpoint mismatch")
    audit = row(root / "audit.csv", panel=panel, seed=SEED)
    path = root / f"models/{panel}-{SEED}.npz"
    if image_train.sha(path) != audit["model_sha256"]:
        raise ValueError("Spatial head digest mismatch")
    point = row(
        root / "points.csv", source=panel, target=panel, seed=SEED, method="spatial"
    )
    strength = int(point["strength"])
    locked = row(
        REPORT / "readout/dev/points.csv",
        panel=panel,
        seed=SEED,
        method="spatial",
        split=0,
        strength=strength,
    )
    with np.load(path, allow_pickle=False) as saved:
        if sorted(saved.files) != ["bias", "cut", "strict", "weight"]:
            raise ValueError("Unexpected spatial head fields")
        weight, bias = saved["weight"], saved["bias"]
        if weight.dtype != np.float32 or bias.dtype != np.float32:
            raise ValueError("Expected FP32 spatial coefficients")
        thresholds = {}
        for key in ("cut", "strict"):
            value = saved[key]
            if (
                value.shape != ()
                or not -1 <= value.item() <= 1
                or value.item() != float(point[key])
                or not np.isclose(value.item(), float(locked[key]), rtol=0, atol=1e-7)
            ):
                raise ValueError("Spatial threshold mismatch")
            thresholds[key] = value.item()
    metadata = {
        "panel": panel,
        "seed": SEED,
        "method": "spatial",
        "strength": strength,
        "checkpoint_sha256": checkpoint,
        "head_sha256": audit["model_sha256"],
        **thresholds,
    }
    return weight, bias, metadata


def _export(model, pixels, path):
    rgb = _normalize(torch.from_numpy(pixels)).contiguous()
    torch.jit.save(torch.jit.script(model), str(path))
    path.chmod(0o600)
    restored = torch.jit.load(str(path), map_location="cpu").eval()
    values = {}
    errors = {}
    for mode, size in (("single", 1), ("batch", len(rgb))):
        expected = pose_export._infer(model, rgb, size)
        actual = pose_export._infer(restored, rgb, size)
        values[mode] = actual
        errors[f"{mode}_vs_eager_l2"] = np.linalg.norm(actual - expected, axis=1).max()
    errors["single_vs_batch_l2"] = np.linalg.norm(
        values["single"] - values["batch"], axis=1
    ).max()
    if any(not np.isfinite(v) or v > 1e-4 for v in errors.values()):
        raise ValueError("TorchScript verification embedding mismatch")
    return {
        "model": path.name,
        "model_sha256": image_train.sha(path),
        "model_bytes": path.stat().st_size,
        "device": "cpu",
        "fit_images": len(rgb),
        **errors,
    }


@torch.inference_mode()
def run(runs: Path, out: Path):
    if out.exists():
        raise FileExistsError(out)
    root = runs / "quality/readout-final"
    folder = runs / f"graph_full/results/seed-{SEED}"
    checkpoint = image_train.sha(folder / "A0/final.pt")
    model = image_fit_data._encoder(folder, SEED, "A0").eval()
    out.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=out.parent) as temp:
        stage = Path(temp)
        records = []
        for panel in ("muct", "fei"):
            weight, bias, metadata = _head(root, panel, checkpoint)
            folded = readout_fold.fold(model, weight, bias)
            pixels = readout_fold._fit_crops(runs, panel)
            path = stage / f"spatial-{panel}-{SEED}.pt"
            records.append({**metadata, **_export(folded, pixels, path)})
        metric_study._save(stage / "audit.csv", records)
        stage.rename(out)
    return records


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--runs", type=Path, default=Path("runs"))
    parser.add_argument("--out", type=Path, required=True)
    torch.set_num_threads(2)
    run(**vars(parser.parse_args()))
