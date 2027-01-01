"""Exercise frozen A0 extraction on CPU with one unique pixel code per image."""

import csv
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from face.studies import metric_encode as encode
from face.studies import metric_panel


class PixelCode(torch.nn.Module):
    def __init__(self, seed):
        super().__init__()
        self.seed = seed

    def forward(self, x):
        assert not self.training and x.dtype == torch.float32
        assert x.storage_offset() == 0
        codes = (x[:, 0, 0, 0] * 127.5 + 127.5).round().long()
        return torch.nn.functional.one_hot(codes + self.seed, 512).float()


@pytest.fixture
def toy(tmp_path, monkeypatch):
    # Offset the source buffer itself. The photo stream ends in an eight-row batch.
    rgb = np.zeros((137, 112, 112, 3), dtype=np.uint8)
    rgb[:, 0, 0, 0] = np.arange(137)
    photo = rgb[1:].reshape(17, 8, 112, 112, 3)
    monkeypatch.setattr(encode.metric_views, "build", lambda *_: photo)
    monkeypatch.setattr(encode.image_train, "SEEDS", (42, 43))

    def model(path, seed, arm):
        assert path == tmp_path / f"seed-{seed}" and arm == "A0"
        return PixelCode(seed)

    monkeypatch.setattr(encode.image_fit_data, "_encoder", model)
    return tmp_path, rgb


@pytest.mark.parametrize("photo", [True, False])
def test_ordered_vectors_and_cpu_audit(toy, monkeypatch, photo):
    root, rgb = toy
    out = root / "vectors"
    if photo:
        expected = {"photo": rgb[1:]}
        views = 8
    else:
        expected = {"val": rgb[1:131], "test": rgb[107:]}
        views = metric_panel.VIEWS
        splits = {k: SimpleNamespace(cache=list(v)) for k, v in expected.items()}
        monkeypatch.setattr(metric_panel, "load_panel", lambda _: splits)
    args = (root, root / "source", root / "pilot" if photo else None, out, "cpu")
    encode.run(*args)
    with (out / "audit.csv").open() as stream:
        rows = list(csv.DictReader(stream))
    assert len(rows) == 2 * len(expected)
    for seed in (42, 43):
        with np.load(out / f"seed-{seed}.npz", allow_pickle=False) as vectors:
            assert set(vectors.files) == set(expected)
            for key, pixels in expected.items():
                z = vectors[key]
                assert z.shape == (len(pixels) // views, views, 512)
                assert z.dtype == np.float32
                indices = pixels[:, 0, 0, 0].astype(int) + seed
                np.testing.assert_array_equal(z.reshape(-1, 512), np.eye(512)[indices])
                (row,) = [
                    r for r in rows if int(r["seed"]) == seed and r["split"] == key
                ]
                assert int(row["images"]) == len(pixels) and int(row["checked"]) == 8
                assert float(row["max_l2"]) == float(row["max_cosine_abs"]) == 0
    with pytest.raises(FileExistsError):
        encode.run(*args)


def test_replay_enforces_stricter_metric_tolerance(toy):
    _, rgb = toy
    pixels = rgb[1:9].reshape(1, 8, 112, 112, 3)
    model = PixelCode(42).eval()
    z = encode._encode(model, pixels, "cpu")
    z[0, -1, -1] = 0.0015
    z /= np.linalg.norm(z, axis=-1, keepdims=True)
    with pytest.raises(ValueError, match="replay|tolerance"):
        encode._check(model, pixels, z)


@pytest.mark.parametrize("index", [0, -1])
def test_swapped_vectors_at_either_end_block_publication(toy, monkeypatch, index):
    root, _ = toy
    original = encode._encode

    def swapped(*args):
        z = original(*args)
        flat = z.reshape(-1, 512)
        flat[[index, 50]] = flat[[50, index]]
        return z

    monkeypatch.setattr(encode, "_encode", swapped)
    out = root / "vectors"
    with pytest.raises(ValueError, match="tolerance|replay"):
        encode.run(root, root, root, out, "cpu")
    assert not out.exists() and not list(root.glob(".encode-*"))
