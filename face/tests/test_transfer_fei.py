"""CPU checks for sparse FEI coverage, training views and local cache integrity."""

import csv
import hashlib
import json

import numpy as np
import pytest
import torch
from PIL import Image

from face.studies import transfer_fei as fei


def _sample():
    # Five owners and fourteen slots stress the ten-image transform adapter.
    crops = np.random.default_rng(291).integers(
        0, 256, (5, 14, 112, 112, 3), dtype=np.uint8
    )
    mask = np.ones((5, 14), dtype=bool)
    mask[0, 0] = mask[2, 4] = mask[-1, -1] = False
    crops[~mask] = 0
    return crops, mask


def test_flip_and_zoom_follow_original_mask_and_pixels():
    crops, mask = _sample()
    views = fei._views(crops, mask)
    assert set(views) == {"orig", "flip", "zoom"}
    assert views["orig"].shape == (67, 1, 112, 112, 3)
    np.testing.assert_array_equal(views["orig"][:, 0], crops[mask])
    np.testing.assert_array_equal(views["flip"][:, 0], crops[mask][:, :, ::-1])
    for image, zoom in zip(crops[mask], views["zoom"][:, 0], strict=True):
        expected = Image.fromarray(image).crop((3, 3, 109, 109))
        expected = expected.resize((112, 112), Image.Resampling.BILINEAR)
        np.testing.assert_array_equal(zoom, np.asarray(expected))


@pytest.mark.parametrize("fault", ["nan", "zero", "width", "rows"])
def test_panel_requires_one_finite_unit_vector_per_valid_image(fault):
    valid = np.eye(512, dtype=np.float32)[:8]
    if fault == "nan":
        valid[0, 0] = np.nan
    elif fault == "zero":
        valid[0] = 0
    elif fault == "width":
        valid = valid[:, :128]
    else:
        valid = valid[:7]
    with pytest.raises(ValueError, match="finite unit"):
        fei._panel(valid, np.ones((2, 4), bool))


def test_mobile_single_image_chw_and_normalization():
    class Session:
        def run(self, _, feed):
            tensor = feed["input.1"]
            assert tensor.shape == (1, 3, 112, 112) and tensor.dtype == np.float32
            np.testing.assert_array_equal(tensor[0, :2, 0, 0], [-1, 1])
            z = np.zeros((1, 512), np.float32)
            z[0, :2] = [3, 4]
            return [z]

    x = np.zeros((2, 112, 112, 3), np.uint8)
    x[..., 1] = 255
    z = fei._mobile(Session(), x)
    np.testing.assert_allclose(z[:, :2], [[0.6, 0.8]] * 2)


class _Toy(torch.nn.Module):
    def forward(self, x):
        assert not self.training and x.device.type == "cpu"
        codes = (x[:, 0, 0, 0] * 127.5 + 127.5).round().long()
        return torch.nn.functional.one_hot(codes, 512).float()


@pytest.fixture
def sample(monkeypatch, tmp_path):
    crops, mask = _sample()
    views = fei._views(crops, mask)
    mobile = fei._panel(np.eye(512, dtype=np.float32)[: mask.sum()], mask)
    monkeypatch.setattr(fei, "_inputs", lambda: (views, mask, mobile, {}))

    def model(folder, seed, arm):
        assert folder.name == f"seed-{seed}" and arm == "A0"
        (folder / arm).mkdir(parents=True)
        (folder / arm / "final.pt").write_bytes(bytes([seed]))
        return _Toy()

    monkeypatch.setattr(fei.image_fit_data, "_encoder", model)
    return tmp_path / "fei", mask, views


def test_masked_artifacts_and_replay(sample, tmp_path):
    out, mask, views = sample
    fei.run(tmp_path, out, torch.device("cpu"))
    meta = json.loads((out / "metadata.json").read_text())
    for name in ("mask", "mobile"):
        path = out / f"{name}.npy"
        assert path.stat().st_mode & 0o077 == 0
        assert hashlib.sha256(path.read_bytes()).hexdigest() == meta[name + "_sha256"]
    np.testing.assert_array_equal(np.load(out / "mask.npy"), mask)
    assert not np.load(out / "mobile.npy")[~mask].any()
    with (out / "audit.csv").open() as f:
        rows = list(csv.DictReader(f))
    assert [int(r["seed"]) for r in rows] == [42, 43, 44, 45]
    for row in rows:
        assert row["images_per_variant"] == "67" and row["cpu_checked"] == "24"
        assert float(row["max_l2"]) == 0
        path = out / f"seed-{row['seed']}.npz"
        assert path.stat().st_mode & 0o077 == 0
        assert hashlib.sha256(path.read_bytes()).hexdigest() == row["vectors"]
        with np.load(path, allow_pickle=False) as cached:
            assert set(cached.files) == set(views)
            for key, valid in views.items():
                z = cached[key]
                assert z.shape == (5, 14, 512) and z.dtype == np.float32
                assert not z[~mask].any()
                np.testing.assert_array_equal(
                    z[mask].argmax(axis=-1), valid[:, 0, 0, 0, 0]
                )
    with pytest.raises(FileExistsError):
        fei.run(tmp_path, out, torch.device("cpu"))


def test_failed_replay_does_not_publish_cache(sample, tmp_path, monkeypatch):
    out, _, views = sample
    encode = fei.metric_encode._encode

    def swapped(model, images, device):
        z = encode(model, images, device)
        return z[::-1].copy() if images is views["zoom"] else z

    monkeypatch.setattr(fei.metric_encode, "_encode", swapped)
    with pytest.raises(ValueError, match="tolerance|replay"):
        fei.run(tmp_path, out, torch.device("cpu"))
    assert not out.exists() and not list(tmp_path.glob(".fei-*"))
