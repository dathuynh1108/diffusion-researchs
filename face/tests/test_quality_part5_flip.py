"""Check Part 5 provenance, orientation, CPU replay and atomic publication."""

import csv
import hashlib

import numpy as np
import pytest
import torch

from face.studies import quality_part5_flip as flip


class _Toy(torch.nn.Module):
    def forward(self, images):
        assert images.device.type == "cpu" and not self.training
        codes = (127.5 * images[:, 0, 0, 0] + 127.5).round().long()
        return torch.nn.functional.one_hot(codes, 512).float()


def _sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


@pytest.fixture
def panel(tmp_path, monkeypatch):
    root, work, archive, primary, pilot, out = (
        tmp_path / name
        for name in ("graph", "multiview", "archive", "metric", "pilot", "part5-flip")
    )
    folder = work / "part5"
    folder.mkdir(parents=True)
    pixels, vectors = {}, {}
    # Deliberately store test first. Only a horizontal flip brings the +64
    # marker to the top-left pixel, and both splits preserve their own order.
    for name, offset in (("test", 32), ("val", 0)):
        codes = np.arange(16, dtype=np.uint8).reshape(2, 8) + offset
        images = np.zeros((2, 8, 112, 112, 3), dtype=np.uint8)
        images[:, :, 0, 0, 0] = codes
        images[:, :, 0, -1, 0] = codes + 64
        pixels[name] = images
        vectors[name] = np.eye(512, dtype=np.float32)[codes]

    rows = []
    for seed in (42, 43, 44, 45):
        checkpoint = root / "results" / f"seed-{seed}" / "A0" / "final.pt"
        checkpoint.parent.mkdir(parents=True)
        checkpoint.write_bytes(bytes([seed]))
        path = folder / f"seed-{seed}.npz"
        np.savez(path, **vectors)
        rows.append(
            {"seed": seed, "checkpoint": _sha(checkpoint), "vectors": _sha(path)}
        )
    flip.metric_study._save(folder / "audit.csv", rows)

    def build(a, b, c, *, part5):
        assert part5 and (a, b, c) == (archive, primary, pilot)
        return pixels

    def model(directory, seed, arm):
        assert directory == root / "results" / f"seed-{seed}" and arm == "A0"
        return _Toy()

    # Keep the original hash and checkpoint checks with a small test panel.
    load = flip.metric_study._load

    def tiny_load(path, layout):
        assert path.parent == folder and layout == (1000, 1000, 8)
        return load(path, (2, 2, 8))

    monkeypatch.setattr(flip.balanced_extract, "build", build)
    monkeypatch.setattr(flip.image_fit_data, "_encoder", model)
    monkeypatch.setattr(flip.metric_study, "_load", tiny_load)
    args = (root, work, archive, primary, pilot, out, torch.device("cpu"))
    return args, pixels, rows


def test_only_reflections_are_encoded_and_audited(panel, monkeypatch):
    args, pixels, rows = panel
    out = args[-2]
    encode = flip.metric_encode._encode
    calls = []

    def only_flips(model, images, device):
        assert (images[:, :, 0, 0, 0] >= 64).all()
        calls.append(images.shape)
        return encode(model, images, device)

    monkeypatch.setattr(flip.metric_encode, "_encode", only_flips)
    flip.run(*args)
    assert len(calls) == 8
    with (out / "audit.csv").open() as f:
        audit = list(csv.DictReader(f))
    for row, original in zip(audit, rows, strict=True):
        for key, value in original.items():
            assert row[key] == str(value)
        assert row["images"] == "32" and row["checked"] == "32"
        for key in ("max_abs", "max_l2", "max_cosine_abs"):
            assert float(row[key]) == 0
        path = out / f"seed-{row['seed']}-flip.npz"
        assert _sha(path) == row["flipped"] != row["vectors"]
        assert not (out / f"seed-{row['seed']}.npz").exists()
        with np.load(path, allow_pickle=False) as saved:
            assert sorted(saved.files) == ["test", "val"]
            for name, images in pixels.items():
                z = saved[name]
                assert z.dtype == np.float32 and z.shape == (2, 8, 512)
                expected = np.eye(512)[images[:, :, 0, -1, 0]]
                np.testing.assert_array_equal(z, expected)
    with pytest.raises(FileExistsError):
        flip.run(*args)


@pytest.mark.parametrize("fault", ["checkpoint", "vectors", "original", "flipped"])
def test_bad_pair_never_publishes(panel, monkeypatch, fault):
    args, pixels, _ = panel
    root, work = args[:2]
    out = args[-2]
    if fault == "checkpoint":
        (root / "results/seed-43/A0/final.pt").write_bytes(b"bad")
    elif fault == "vectors":
        (work / "part5/seed-43.npz").write_bytes(b"bad")
    elif fault == "original":
        pixels["test"][0, 0, 0, 0, 0] += 1
    else:
        encode = flip.metric_encode._encode

        def swapped(*inputs):
            return encode(*inputs)[::-1].copy()

        monkeypatch.setattr(flip.metric_encode, "_encode", swapped)
    with pytest.raises(ValueError, match="Unexpected input|tolerance|replay"):
        flip.run(*args)
    assert not out.exists() and not list(out.parent.glob("part5-flip-*"))
