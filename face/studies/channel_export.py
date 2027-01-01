"""Export a single-pass seed-42 channel residual verifier and audit MUCT calibration."""

import argparse
import csv
import hashlib
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from ..artifacts import write_json
from . import (
    camera_scores,
    channel_transfer,
    image_export,
    image_fit_data,
    image_train,
    pose_export,
    quality_export,
    transfer_features,
)
from .image_batches import _normalize
from .quality_alignment import _unit

MODEL = "arcface-channel-512.pt"
_SHAPES = {"B": (512, 512), "mu_u": (512,), "mu_z": (512,), "matrix": (512, 512)}


class ChannelVerifier(nn.Module):
    """One RGB input, one backbone pass and a unit output per image."""

    def __init__(self, backbone, head):
        super().__init__()
        encoder = backbone.encoder
        if not isinstance(encoder[11], nn.BatchNorm2d) or not isinstance(
            encoder[12], nn.Flatten
        ):
            raise TypeError("Expected final spatial BN at A0 layer 11")
        self.spatial = encoder[:12]
        self.embedding = encoder[12:]
        for key in _SHAPES:
            self.register_buffer(key, torch.tensor(head[key], dtype=torch.float32))

    def forward(self, rgb: torch.Tensor) -> torch.Tensor:
        if (
            rgb.dtype != torch.float32
            or rgb.dim() != 4
            or rgb.shape[1:] != (3, 112, 112)
        ):
            raise ValueError("Expected FP32 RGB [N,3,112,112]")
        features = self.spatial(rgb)
        u = features.mean((2, 3))
        z = F.normalize(self.embedding(features), dim=1)
        residual = (z - self.mu_z) - (u - self.mu_u) @ self.B
        return F.normalize(residual @ self.matrix, dim=1)


def _head(path):
    with np.load(path, allow_pickle=False) as file:
        if sorted(file.files) != sorted([*_SHAPES, "cut"]):
            raise ValueError("Unexpected channel head fields")
        head = {key: file[key] for key in file.files}
    for name, array in head.items():
        if array.dtype != np.float64 or not np.isfinite(array).all():
            raise ValueError("Expected finite FP64 head parameters")
        if name in _SHAPES and array.shape != _SHAPES[name]:
            raise ValueError("Expected a 512-dimensional channel head")
    cut = head.pop("cut")
    if cut.size != 1 or not -1 <= cut.item() <= 1:
        raise ValueError("Expected one cosine cutoff")
    return head, float(cut.item())


def _project(z, u, head):
    residual = (_unit(z) - head["mu_z"]) - (u - head["mu_u"]) @ head["B"]
    return _unit(residual @ head["matrix"])


def _inputs(runs, checkpoint):
    source = runs / "quality/layers/muct-42.npz"
    with (transfer_features.REPORT / "audit.csv").open(encoding="utf-8") as file:
        (row,) = (
            r
            for r in csv.DictReader(file)
            if r["panel"] == "muct" and r["seed"] == "42"
        )
    pixels = transfer_features._crops(runs, "muct")
    if (
        row["device"] != "mps"
        or row["checkpoint"] != checkpoint
        or row["features"] != image_train.sha(source)
        or row["rgb_sha256"] != hashlib.sha256(pixels).hexdigest()
    ):
        raise ValueError("MUCT calibration provenance mismatch")
    _, cal, _ = channel_transfer.split("muct")
    with np.load(source, allow_pickle=False) as data:
        z, u = data["z"], data["u11"]
    if any(a.shape != (276, 3, 10, 512) or a.dtype != np.float32 for a in (z, u)):
        raise ValueError("Invalid MUCT activation layout")
    z = image_export._checked(z[cal, 0], (69, 10, 512))
    u = u[cal, 0]
    if not np.isfinite(u).all():
        raise ValueError("Invalid layer 11 means")
    images = pixels[cal].reshape(-1, 112, 112, 3)
    x = _normalize(torch.from_numpy(images)).contiguous()
    return x, z.reshape(-1, 512), u.reshape(-1, 512), row["features"]


def _cpu_reference(backbone, x, head):
    # Match the single-image convolution path. The NumPy reference uses all
    # original FP64 head coefficients and the same extractor as the MPS cache.
    rows = [transfer_features._batch(backbone, rgb) for rgb in x.split(1)]
    z = torch.cat([r["z"] for r in rows]).numpy()
    u = torch.cat([r["u11"] for r in rows]).numpy()
    return _project(z, u, head)


def _at_cut(reference, actual, cut):
    genuine = np.eye(len(reference), dtype=bool)
    changed = (actual > cut) != (reference > cut)
    return {
        "false_accepts": int((actual[~genuine] > cut).sum()),
        "changed_impostors": int(changed[~genuine].sum()),
        "changed_genuine": int(changed[genuine].sum()),
        "max_score_error": float(np.max(np.abs(actual - reference))),
    }


def _selection_replay(runs, head, cut, single):
    """Separate rounding in the spectral basis change from export rounding."""
    selection = transfer_features.REPORT.parent / "muct/selection.csv"
    with selection.open(encoding="utf-8") as file:
        (record,) = (
            r
            for r in csv.DictReader(file)
            if r["held"] == "all"
            and r["method"] == "channel"
            and r["seed"] == "42"
            and r["selected"] == "1"
        )
    strength = float(record["strength"])
    z, u = channel_transfer.features(runs, "muct", 42)
    fit, cal, _ = channel_transfer.split("muct")
    keep, mask, _ = channel_transfer.layout("muct", None)
    model = channel_transfer.fit(z[fit][:, :, keep], u[fit][:, :, keep], "channel")
    for key in _SHAPES:
        expected = model.matrix(strength) if key == "matrix" else getattr(model, key)
        if not np.array_equal(expected, head[key]):
            raise ValueError("Channel head refit disagrees with saved coefficients")
    basis = model.residual(z[cal, 0][:, keep], u[cal, 0][:, keep]) @ model.axes
    reference = channel_transfer.pairs(_unit(basis * model.scale(strength)), mask)
    if float(record["cut"]) != cut or channel_transfer.calibrate(reference)[1] != cut:
        raise ValueError("Stored threshold differs from the selected spectral cutoff")
    matrix = channel_transfer.pairs(model.encode(z[cal, 0], u[cal, 0], strength), mask)
    script = camera_scores._scores(single.reshape(-1, 2, 5, 512))
    return {
        "fit_people": len(fit),
        "strength": strength,
        "head_refit_exact": True,
        "spectral_false_accepts": int(
            (reference[~np.eye(len(cal), dtype=bool)] > cut).sum()
        ),
        "matrix_vs_spectral": _at_cut(reference, matrix, cut),
        "single_vs_spectral": _at_cut(reference, script, cut),
        "single_vs_matrix": _at_cut(matrix, script, cut),
    }


@torch.inference_mode()
def run(runs: Path, out: Path):
    if out.exists():
        raise FileExistsError(out)
    folder = runs / "graph_full/results/seed-42"
    path = runs / "quality/channel-models/muct-42.npz"
    head, cut = _head(path)
    backbone = image_fit_data._encoder(folder, 42, "A0").eval()
    checkpoint = image_train.sha(folder / "A0/final.pt")
    x, z, u, digest = _inputs(runs, checkpoint)
    cached = _project(z, u, head)
    scores = camera_scores._scores(cached.reshape(-1, 2, 5, 512))
    expected = camera_scores._calibrate(scores, np.ones((1, len(scores)), int))[0]
    if abs(expected - cut) > 1e-12:
        raise ValueError(f"Stored cutoff {cut} disagrees with MPS replay {expected}")
    cpu = _cpu_reference(backbone, x, head)
    verifier = ChannelVerifier(backbone, head).eval()
    out.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=out.parent, prefix=".channel-export-") as tmp:
        stage = Path(tmp)
        model = stage / MODEL
        torch.jit.save(torch.jit.script(verifier), str(model))
        loaded = torch.jit.load(str(model), map_location="cpu").eval()
        single = pose_export._infer(loaded, x, 1)
        batch = pose_export._infer(loaded, x, 32)
        audit = {
            "seed": 42,
            "encoder": "A0",
            "epoch": 77,
            "layer": 11,
            "input": "aligned RGB FP32 [N,3,112,112], (pixel-127.5)/127.5",
            "dimension": 512,
            "unit_output": True,
            "flip_inference": False,
            "threshold_embedded": False,
            "device": "cpu",
            "split": "MUCT endpoint calibration",
            "images": len(x),
            "unordered_pairs": len(x) * (len(x) - 1) // 2,
            "model_bytes": model.stat().st_size,
            "encoder_sha256": checkpoint,
            "features_sha256": digest,
            "head_sha256": image_train.sha(path),
            "model_sha256": image_train.sha(model),
            "single_vs_cpu_numpy": quality_export._compare(single, cpu, 1e-5),
            "single_vs_mps_numpy": quality_export._compare(single, cached, 1e-3),
            "single_vs_batch32": quality_export._compare(single, batch, 1e-3),
            "stored_cut": cut,
            "at_stored_cut": _selection_replay(runs, head, cut, single),
            "calibration": pose_export._replay(cached, cpu, single),
        }
        write_json(stage / "audit.json", audit)
        stage.rename(out)
    return audit


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("runs", "out"):
        parser.add_argument("--" + key, type=Path, required=True)
    torch.set_num_threads(2)
    print(json.dumps(run(**vars(parser.parse_args())), indent=2))
