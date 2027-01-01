"""Frozen A0 layer means and unit vectors, in [owner,orig/flip/zoom,view,channel] order.

Use transfer_fei for the FEI reference and camera_extract for MUCT. Replays
can direct the audit to a fresh --out folder to preserve published results.
"""

import argparse
import copy
import csv
import hashlib
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import torch
from torch.nn.functional import normalize

from . import (
    camera_extract,
    camera_study,
    image_export,
    image_fit_data,
    image_train,
    pose_augment,
    quality_features,
)
from .image_batches import _normalize

VIEWS = ("orig", "flip", "zoom")
MAPS = {6: (128, 28), 8: (256, 14), 11: (512, 7)}
FEI_RGB = "c0f30a6075fe3cf34405212fec6bd4192a9dd3cb9cbf3cf2567479e18ee1113b"
REPORT = Path(__file__).resolve().parents[1] / "reports/digiface/transfer/layers"


def _crops(runs, panel):
    if panel == "muct":
        data = camera_extract.checked(runs / "multiview/muct", "crops")
        if data.shape != (276, 2, 5, 112, 112, 3):
            raise ValueError("Unexpected MUCT lighting/camera axes")
        pixels = data.reshape(276, 10, 112, 112, 3)
    elif panel == "fei":
        path = runs / "quality/fei-crops.npy"
        if path.exists():
            pixels = np.load(path, allow_pickle=False)
        else:
            from . import pose_fei, pose_fei_local, pose_middle

            detector, _ = pose_middle._sessions(pose_fei.ROOT)
            data, scores = pose_fei_local.replay(detector)
            if not np.all(scores[:, :10, 0] >= pose_fei.MIN_SCORE):
                raise ValueError("Incomplete FEI views 1-10")
            pixels = np.ascontiguousarray(data[:, :10])
        if (
            pixels.shape != (200, 10, 112, 112, 3)
            or hashlib.sha256(pixels).hexdigest() != FEI_RGB
        ):
            raise ValueError("FEI views 1-10 or alignment changed")
    else:
        raise ValueError("Unknown panel")
    if pixels.dtype != np.uint8 or not pixels.any(axis=(2, 3, 4)).all():
        raise ValueError("Expected aligned RGB crops in every slot")
    return pixels


def _reference(runs, panel, seed, checkpoint):
    if panel == "muct":
        z = camera_study._panel("a0", seed, runs / "graph_full", runs / "multiview")
        return z.reshape(276, 1, 10, 512)
    root = runs / "quality/fei"
    with (root / "audit.csv").open(encoding="utf-8") as f:
        (record,) = [row for row in csv.DictReader(f) if int(row["seed"]) == seed]
    path = root / f"seed-{seed}.npz"
    if record["checkpoint"] != checkpoint or image_train.sha(path) != record["vectors"]:
        raise ValueError("Mismatched FEI reference or checkpoint")
    with np.load(path, allow_pickle=False) as data:
        return np.stack([data[key][:, :10] for key in VIEWS], axis=1)


def _batch(model, images):
    pooled = {}
    x = images
    for index, layer in enumerate(model.encoder):
        x = layer(x)
        if index in MAPS:
            channels, side = MAPS[index]
            if x.shape[1:] != (channels, side, side) or x.dtype != torch.float32:
                raise ValueError(f"Unexpected A0 activation at layer {index}")
            pooled[f"u{index}"] = x.mean((2, 3))
    return {"z": normalize(x, dim=1), **pooled}


def _stream(model, pixels, device):
    flat = pixels.reshape(-1, 112, 112, 3)
    result = {}
    for start in range(0, len(flat), 96):
        rgb = torch.from_numpy(flat[start : start + 96]).to(device)
        for name, values in _batch(model, _normalize(rgb)).items():
            result.setdefault(name, []).append(values.cpu().numpy())
    arrays = {
        k: np.concatenate(parts).reshape(len(pixels), 10, -1)
        for k, parts in result.items()
    }
    image_export._checked(arrays["z"], (len(pixels), 10, 512))
    for index in MAPS:
        u = arrays[f"u{index}"]
        if u.dtype != np.float32 or not np.isfinite(u).all():
            raise ValueError("Invalid pooled activations")
    return arrays


def _cpu_replay(cpu, pixels, arrays):
    ix = [0, 1, 2, 3, -4, -3, -2, -1]
    rgb = pixels.reshape(-1, 112, 112, 3)[ix]
    inputs = (
        torch.from_numpy(rgb.transpose(0, 3, 1, 2).copy()).float() - 127.5
    ) / 127.5
    expected = _batch(cpu, inputs)
    expected["z"] = cpu(inputs)
    errors = {}
    for key, tensor in expected.items():
        ref = tensor.numpy().astype(np.float64)
        actual = arrays[key].reshape(-1, ref.shape[1])[ix]
        delta = np.linalg.norm(ref - actual, axis=1)
        error = np.max(delta / np.maximum(np.linalg.norm(ref, axis=1), 1e-8))
        if not np.isfinite(error) or error > 1e-3:
            raise ValueError(f"Failed CPU replay for {key}")
        errors[f"cpu_{key}_max_relative_l2"] = float(error)
    return errors


@torch.inference_mode()
def _extract(cpu, pixels, device):
    model = copy.deepcopy(cpu).to(device)
    streams, errors = [], {}
    for name in VIEWS:
        rgb = pixels if name == "orig" else pose_augment.transform(pixels, name)
        arrays = _stream(model, rgb, device)
        for key, error in _cpu_replay(cpu, rgb, arrays).items():
            errors[key] = max(errors.get(key, 0), error)
        streams.append(arrays)
    return {k: np.stack([s[k] for s in streams], axis=1) for k in streams[0]}, errors


def _save(path, arrays):
    with TemporaryDirectory(dir=path.parent) as tmp:
        stage = Path(tmp) / path.name
        np.savez(stage, **arrays)
        stage.chmod(0o600)
        with np.load(stage, allow_pickle=False) as restored:
            for key, value in arrays.items():
                np.testing.assert_array_equal(restored[key], value)
        path.hardlink_to(stage)


def run(runs, panel, device, out=REPORT):
    root = runs / "quality/layers"
    root.mkdir(parents=True, exist_ok=True)
    out.mkdir(parents=True, exist_ok=True)
    audit = out / "audit.csv"
    if audit.exists():
        with audit.open(encoding="utf-8") as f:
            if any(row["panel"] == panel for row in csv.DictReader(f)):
                raise FileExistsError(f"Use a fresh --out for {panel}")
    pixels = _crops(runs, panel)
    digest = hashlib.sha256(pixels).hexdigest()
    for seed in image_train.SEEDS:
        path = root / f"{panel}-{seed}.npz"
        if path.exists():
            raise FileExistsError(path)
        source = runs / "graph_full/results" / f"seed-{seed}"
        cpu = image_fit_data._encoder(source, seed, "A0").eval()
        checkpoint = image_train.sha(source / "A0/final.pt")
        ref = _reference(runs, panel, seed, checkpoint)
        arrays, errors = _extract(cpu, pixels, device)
        delta = quality_features._compare(ref, arrays["z"][:, : ref.shape[1]])
        _save(path, arrays)
        row = dict(
            panel=panel,
            seed=seed,
            device=str(device),
            checkpoint=checkpoint,
            rgb_sha256=digest,
            features=image_train.sha(path),
            images=len(pixels) * 30,
            reference_checked=ref.size // 512,
            reference_max_abs=delta["max_abs"],
            reference_max_l2=delta["max_l2"],
            cpu_checked=8 * len(VIEWS),
            **errors,
        )
        with audit.open("a", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=list(row), lineterminator="\n")
            if not f.tell():
                writer.writeheader()
            writer.writerow(row)
        print(panel, seed, delta, errors, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--runs", type=Path, default=Path("runs"))
    parser.add_argument("--panel", choices=("muct", "fei"), required=True)
    parser.add_argument("--out", type=Path, default=REPORT)
    parser.add_argument("--device", type=torch.device, default="mps")
    torch.set_num_threads(2)
    run(**vars(parser.parse_args()))
