"""Synthetic Pgu-Face transform, ordering and readout cache checks."""

import csv

import numpy as np
import pytest
import torch

from face.studies import pose_augment
from face.studies import readout_pgu as pgu


def test_four_view_transforms_match_original_operations():
    pixels = np.random.default_rng(85).integers(
        0, 256, (5, 4, 112, 112, 3), dtype=np.uint8
    )
    actual = pgu.variants(pixels)
    assert actual.shape == (5, 3, 4, 112, 112, 3) and actual.dtype == np.uint8
    np.testing.assert_array_equal(actual[:, 0], pixels)
    for i, name in enumerate(("flip", "zoom"), 1):
        expected = pose_augment.transform(pixels.reshape(-1, 10, 112, 112, 3), name)
        np.testing.assert_array_equal(actual[:, i], expected.reshape(pixels.shape))
    with pytest.raises(ValueError, match="four ordered"):
        pgu.variants(pixels[:, :3])


def _toy_extract(model, rgb, device):
    assert not model.training and device.type == "cpu"
    code = rgb[..., 0, 0, 0].astype(np.float32)
    x = np.broadcast_to(code[..., None, None], (*code.shape, 512, 49)).copy()
    return x, x[..., 0] + 1


@pytest.fixture
def source(tmp_path, monkeypatch):
    checkpoint = tmp_path / "graph_full/results/seed-42/A0/final.pt"
    checkpoint.parent.mkdir(parents=True)
    checkpoint.write_bytes(b"fixture")
    (tmp_path / "quality").mkdir()
    pixels = np.full((2, 4, 112, 112, 3), 81, dtype=np.uint8)
    pixels[:, :, 0, 0, 0] = np.arange(1, 9).reshape(2, 4)
    pixels[:, :, 0, -1, 0] = np.arange(11, 19).reshape(2, 4)
    digest = pgu.image_train.sha(checkpoint)
    monkeypatch.setattr(pgu, "OWNERS", 2)
    monkeypatch.setattr(pgu.image_train, "SEEDS", (42,))
    monkeypatch.setattr(pgu, "_checkpoint", lambda seed: digest)
    monkeypatch.setattr(pgu.readout_check, "external_pixels", lambda runs: pixels)
    monkeypatch.setattr(
        pgu.image_fit_data, "_encoder", lambda *args: torch.nn.Identity()
    )
    monkeypatch.setattr(pgu.readout_features, "extract", _toy_extract)
    return tmp_path, pixels


def test_seed_roundtrip_and_drift(source):
    runs, pixels = source
    out = runs / "quality/readout-pgu"
    pgu.run(runs, torch.device("cpu"))
    with (out / "audit.csv").open() as f:
        (audit,) = csv.DictReader(f)
    assert audit["images"] == "24" and audit["cpu_images"] == "12"
    assert float(audit["map_relative_l2"]) == float(audit["affine_relative_l2"]) == 0
    x, y = pgu.load(runs, 42)
    assert x.shape == (2, 3, 4, 512, 49) and x.dtype == np.float32
    assert y.shape == (2, 3, 4, 512) and y.dtype == np.float64
    expected = pgu.variants(pixels)[..., 0, 0, 0]
    np.testing.assert_array_equal(x[..., 0, 0], expected)
    np.testing.assert_array_equal(y[..., 0], expected + 1)
    with pytest.raises(FileExistsError):
        pgu.run(runs, torch.device("cpu"))
    path = out / "pgu-42.npz"
    assert path.stat().st_mode & 0o077 == 0
    with path.open("ab") as f:
        f.write(b"changed")
    with pytest.raises(ValueError, match="cache drift"):
        pgu.load(runs, 42)


@pytest.mark.parametrize("fault", ["checkpoint", "maps", "affine"])
def test_invalid_replay_never_publishes(source, monkeypatch, fault):
    runs, _ = source
    if fault == "checkpoint":
        monkeypatch.setattr(pgu, "_checkpoint", lambda seed: "0" * 64)
    else:

        def drift(model, rgb, device):
            x, y = _toy_extract(model, rgb, device)
            if rgb.ndim == 4:
                (x if fault == "maps" else y)[-1] += 1
            return x, y

        monkeypatch.setattr(pgu.readout_features, "extract", drift)
    with pytest.raises(ValueError, match="drift"):
        pgu.run(runs, torch.device("cpu"))
    assert not list((runs / "quality").iterdir())
