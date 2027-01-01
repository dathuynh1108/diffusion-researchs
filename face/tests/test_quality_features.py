"""Check pooling and full-stream A0 replay without loading trained models."""

import csv
import hashlib
from types import SimpleNamespace

import numpy as np
import pytest
import torch
from torch import nn

from face.artifacts import Embedding
from face.studies import quality_features as study


class Tile(nn.Module):
    def forward(self, x):
        return x[:, :1, :7, :7].expand(-1, 512, -1, -1)


class Readout(nn.Module):
    def forward(self, x):
        return x.reshape(len(x), 512, 49)[:, :, 0]


def _model():
    bn = nn.BatchNorm2d(512)
    with torch.no_grad():
        bn.bias.copy_(torch.linspace(1, 3, 512))
    return Embedding(
        nn.Sequential(Tile(), bn, nn.Flatten(), Readout(), nn.Identity())
    ).eval()


def _pixels(n, views):
    x = np.zeros((n, views, 112, 112, 3), dtype=np.uint8)
    x[:, :, 0, 0, 0] = np.arange(n * views).reshape(n, views)
    return x


def test_spatial_mean_after_bn_and_replay_across_tail_batch():
    model = _model()
    pixels = _pixels(26, 5)
    pooled, replay = study._extract(model, pixels, "cpu")
    x = torch.from_numpy(pixels.reshape(-1, 112, 112, 3)).permute(0, 3, 1, 2)
    x = (x.float() - 127.5) / 127.5
    with torch.inference_mode():
        expected = model.encoder[:-3](x).mean((2, 3)).numpy()
        raw = model(x).numpy()
    assert pooled.shape == replay.shape == (26, 5, 512)
    assert pooled.dtype == np.float32 and not model.encoder[-3]._forward_pre_hooks
    np.testing.assert_allclose(pooled.reshape(-1, 512), expected, atol=1e-6)
    np.testing.assert_allclose(replay.reshape(-1, 512), raw, atol=1e-6)
    assert np.all(np.linalg.norm(pooled, axis=-1) > 1)


@pytest.fixture
def toy(tmp_path, monkeypatch):
    model = _model()
    photo, five = _pixels(2, 8), _pixels(2, 5)
    monkeypatch.setattr(study.metric_views, "build", lambda *_: photo)
    monkeypatch.setattr(
        study.balanced_extract, "build", lambda *a, **kw: {"val": photo}
    )
    five_cache = SimpleNamespace(cache=list(five.reshape(-1, 112, 112, 3)))
    monkeypatch.setattr(
        study.image_five_panel, "load_panel", lambda _: {"val": five_cache}
    )
    for seed in (42, 43):
        folder = tmp_path / f"graph_full/results/seed-{seed}/A0"
        folder.mkdir(parents=True)
        (folder / "final.pt").write_bytes(b"mock")
        for stream in study.DEFAULTS:
            pixels = five if stream == "five_val" else photo
            path, key = study._reference(tmp_path, stream, seed)
            path.parent.mkdir(parents=True, exist_ok=True)
            with torch.inference_mode():
                z = study.metric_encode._encode(model, pixels, "cpu")
            np.savez(path, **{key: z})

    def encoder(path, seed, arm):
        assert path == tmp_path / f"graph_full/results/seed-{seed}" and arm == "A0"
        return model

    monkeypatch.setattr(study.image_fit_data, "_encoder", encoder)
    return tmp_path, tmp_path / "features"


def test_only_pooled_outputs_and_verified_audit_per_stream(toy):
    root, out = toy
    for seed in (42, 43):
        study.run(root, root, out, "cpu", seeds=(seed,))
    assert {path.name for path in out.iterdir()} == {
        "photo",
        "balanced_val",
        "five_val",
    }
    for folder in out.iterdir():
        assert {p.name for p in folder.iterdir()} == {
            "audit.csv",
            "seed-42.npy",
            "seed-43.npy",
        }
        with (folder / "audit.csv").open() as f:
            rows = list(csv.DictReader(f))
        assert [r["seed"] for r in rows] == ["42", "43"]
        for row in rows:
            path = folder / f"seed-{row['seed']}.npy"
            array = np.load(path, allow_pickle=False)
            assert array.shape == (2, 5 if folder.name == "five_val" else 8, 512)
            assert row["pooled"] == hashlib.sha256(path.read_bytes()).hexdigest()
            assert float(row["max_l2"]) == 0
    with pytest.raises(FileExistsError):
        study.run(root, root, out, "cpu")


def test_replay_guards_middle_rows_before_writing(toy):
    root, out = toy
    path = root / "metric/photo/seed-42.npz"
    with np.load(path) as cache:
        z = cache["photo"]
    z[0, 5] *= -1
    np.savez(path, photo=z)
    with pytest.raises(ValueError, match="replay"):
        study.run(root, root, out, "cpu", streams=("photo",), seeds=(42,))
    assert not out.exists()
