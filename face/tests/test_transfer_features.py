"""Synthetic checks for the ordering, scale and provenance of frozen A0 features."""

import csv
import hashlib

import numpy as np
import pytest
import torch
from torch import nn

from face.artifacts import Embedding
from face.studies import pose_fei_local, pose_middle
from face.studies import transfer_features as study


class _Expand(nn.Module):
    def __init__(self, channels, step, shift):
        super().__init__()
        self.channels = channels
        self.step = step
        self.shift = shift

    def forward(self, x):
        one = x[:, :1, :: self.step, :: self.step] + self.shift
        return one.expand(-1, self.channels, -1, -1)


class _Readout(nn.Module):
    def forward(self, x):
        return x[:, :, 0, 0] + torch.arange(512) / 512


def _model():
    layers = [nn.Identity() for _ in range(12)]
    layers[6] = _Expand(128, 4, 2)
    layers[8] = _Expand(256, 2, 1)
    layers[11] = _Expand(512, 2, 1)
    return Embedding(nn.Sequential(*layers, _Readout())).eval()


def _pixels(n):
    return np.random.default_rng(123).integers(
        0, 256, (n, 10, 112, 112, 3), dtype=np.uint8
    )


def test_spatial_means_and_layout_with_partial_batch():
    pixels = _pixels(10)
    model = _model()
    arrays, errors = study._extract(model, pixels, "cpu")
    assert set(arrays) == {"z", "u6", "u8", "u11"}
    assert all(value.dtype == np.float32 for value in arrays.values())
    assert max(errors.values()) < 1e-5
    for i, name in enumerate(("orig", "flip", "zoom")):
        rgb = pixels if i == 0 else study.pose_augment.transform(pixels, name)
        x = (rgb.astype(np.float32) - 127.5) / 127.5
        for key, step, offset, dim in (
            ("u6", 4, 2, 128),
            ("u8", 8, 3, 256),
            ("u11", 16, 4, 512),
        ):
            mean = x[:, :, ::step, ::step, 0].mean(axis=(2, 3)) + offset
            assert arrays[key].shape == (10, 3, 10, dim)
            expected = np.broadcast_to(mean[:, :, None], (10, 10, dim))
            np.testing.assert_allclose(arrays[key][:, i], expected, atol=1e-5)
        rows = torch.from_numpy(x.reshape(-1, 112, 112, 3)).permute(0, 3, 1, 2)
        z = model(rows).numpy().reshape(10, 10, 512)
        np.testing.assert_allclose(arrays["z"][:, i], z, atol=1e-6)
    arrays["u8"][0, 0, 0] = 0
    with pytest.raises(ValueError, match="u8"):
        study._cpu_replay(model, pixels, {k: v[:, 0] for k, v in arrays.items()})


def test_run_rejects_misalignment_then_saves_verified_layers(tmp_path, monkeypatch):
    pixels, model = _pixels(2), _model()
    monkeypatch.setattr(study, "_crops", lambda *_: pixels)
    monkeypatch.setattr(study.image_train, "SEEDS", (42,))
    monkeypatch.setattr(study.image_fit_data, "_encoder", lambda *_: model)
    folder = tmp_path / "graph_full/results/seed-42/A0"
    folder.mkdir(parents=True)
    (folder / "final.pt").write_bytes(b"model")
    out = tmp_path / "report"
    archive = tmp_path / "quality/layers/muct-42.npz"
    reference = study._extract(model, pixels, "cpu")[0]["z"][:, :1]
    monkeypatch.setattr(study, "_reference", lambda *_: -reference)
    with pytest.raises(ValueError, match="replay mismatch"):
        study.run(tmp_path, "muct", "cpu", out)
    assert not archive.exists()
    monkeypatch.setattr(study, "_reference", lambda *_: reference)
    study.run(tmp_path, "muct", "cpu", out)
    with np.load(archive, allow_pickle=False) as data:
        assert set(data.files) == {"z", "u6", "u8", "u11"}
        np.testing.assert_array_equal(data["z"][:, :1], reference)
    with (out / "audit.csv").open() as f:
        (row,) = list(csv.DictReader(f))
    assert row["features"] == hashlib.sha256(archive.read_bytes()).hexdigest()
    assert row["cpu_checked"] == "24" and row["reference_checked"] == "20"
    with pytest.raises(FileExistsError):
        study.run(tmp_path, "muct", "cpu", out)


def test_fei_replay_uses_exactly_first_ten_views(tmp_path, monkeypatch):
    rgb = np.ones((200, 14, 112, 112, 3), np.uint8)
    rgb[:, :, 0, 0, 0] = np.arange(14)
    rgb[:, 13] = 0
    scores = np.ones((200, 14, 2))
    scores[:, 13] = 0
    monkeypatch.setattr(pose_middle, "_sessions", lambda *_: (None, None))
    monkeypatch.setattr(pose_fei_local, "replay", lambda _: (rgb, scores))
    digest = hashlib.sha256(np.ascontiguousarray(rgb[:, :10])).hexdigest()
    monkeypatch.setattr(study, "FEI_RGB", digest)
    x = study._crops(tmp_path, "fei")
    np.testing.assert_array_equal(x[0, :, 0, 0, 0], np.arange(10))
    scores[0, 9] = 0
    with pytest.raises(ValueError, match="Incomplete"):
        study._crops(tmp_path, "fei")
    (tmp_path / "quality").mkdir()
    np.save(tmp_path / "quality/fei-crops.npy", x[:, ::-1], allow_pickle=False)
    with pytest.raises(ValueError, match="alignment changed"):
        study._crops(tmp_path, "fei")


def test_fei_reference_sha_and_variant_order(tmp_path):
    folder = tmp_path / "quality/fei"
    folder.mkdir(parents=True)
    path = folder / "seed-42.npz"
    # File member order is intentionally unrelated to the public array order.
    data = np.arange(14, dtype=np.float32)[None, :, None]
    np.savez(path, zoom=data + 200, orig=data, flip=data + 100)
    digest = hashlib.sha256(path.read_bytes()).hexdigest()
    (folder / "audit.csv").write_text(f"seed,checkpoint,vectors\n42,test,{digest}\n")
    ref = study._reference(tmp_path, "fei", 42, "test")
    np.testing.assert_array_equal(
        ref[0, :, :, 0], np.arange(10) + 100 * np.arange(3)[:, None]
    )
    with pytest.raises(ValueError, match="Mismatched"):
        study._reference(tmp_path, "fei", 42, "changed")
    path.write_bytes(b"changed")
    with pytest.raises(ValueError, match="Mismatched"):
        study._reference(tmp_path, "fei", 42, "test")
