"""Verify balanced part-4 and part-5 draws and extraction with synthetic pixels."""

import csv
import hashlib
import io
import zipfile

import numpy as np
import pytest
import torch
from PIL import Image

from face.studies import balanced_extract as study
from face.studies import image_five_panel, image_panel, metric_panel

EXPECTED = {
    "val": [
        (6000, [6, 15, 29, 25, 46, 41, 54, 71]),
        (6002, [16, 3, 34, 21, 51, 45, 65, 58]),
    ],
    "test": [
        (6001, [2, 7, 18, 26, 49, 47, 62, 61]),
        (6003, [3, 2, 27, 22, 40, 41, 65, 54]),
    ],
}
PART5_EXPECTED = {
    "val": [
        (8001, [10, 7, 29, 18, 53, 38, 65, 59]),
        (8002, [9, 12, 23, 30, 47, 50, 63, 56]),
    ],
    "test": [
        (8000, [6, 0, 23, 21, 48, 47, 69, 62]),
        (8003, [7, 1, 34, 30, 42, 50, 67, 60]),
    ],
}


def _sample(tmp_path, monkeypatch, duplicate=None, *, part5=False):
    archive = tmp_path / (metric_panel.ARCHIVE if part5 else image_panel.ARCHIVE)
    primary, pilot = tmp_path / "previous", tmp_path / "pilot"
    base, target = (8000, (3, 60)) if part5 else (6000, (3, 54))
    monkeypatch.setattr(image_panel, "PER_SPLIT", 2)
    with zipfile.ZipFile(archive, "w") as source:
        for owner in range(4):
            for slot in range(72):
                pair = (owner, slot)
                color = duplicate if pair == target and duplicate else pair
                image = Image.new("RGB", (112, 112), (*color, 10))
                buffer = io.BytesIO()
                image.save(buffer, "PNG", compress_level=9 if color != pair else 1)
                source.writestr(f"{base + owner}/{slot}.png", buffer.getvalue())

    def inventory(path):
        assert path == pilot
        return {"0"}, {hashlib.sha256(bytes([9, 9, 10]) * 112**2).digest()}

    if part5:
        monkeypatch.setattr(study, "pilot_inventory", inventory)
        monkeypatch.setattr(metric_panel, "VAL_POOL", range(8000, 8003))
        monkeypatch.setattr(metric_panel, "TEST_POOL", range(8003, 8004))
        monkeypatch.setattr(metric_panel, "SIZES", {"val": 2, "test": 1})
        monkeypatch.setattr(metric_panel, "_inventory", lambda path, _: inventory(path))
        monkeypatch.setattr(metric_panel, "ARCHIVE_SIZE", archive.stat().st_size)
        monkeypatch.setattr(
            metric_panel, "SHA256", hashlib.sha256(archive.read_bytes()).hexdigest()
        )
        metric_panel.prepare(archive, pilot, tmp_path / "part4", primary)
        return archive, primary, pilot
    monkeypatch.setattr(image_panel, "pilot_inventory", inventory)
    monkeypatch.setattr(image_five_panel, "pilot_inventory", inventory)
    manifest = image_panel.prepare(archive, pilot, primary)
    monkeypatch.setattr(metric_panel, "PRIMARY_SIZE", archive.stat().st_size)
    monkeypatch.setattr(metric_panel, "PRIMARY_SHA256", manifest["sha256"])
    fingerprints = {k: v["fingerprint"] for k, v in manifest["splits"].items()}
    monkeypatch.setattr(metric_panel, "PRIMARY_FINGERPRINTS", fingerprints)
    return archive, primary, pilot


class PixelCode(torch.nn.Module):
    def forward(self, x):
        assert not self.training and x.dtype == torch.float32
        rgb = (x[:, :, 0, 0] * 127.5 + 127.5).round().long()
        return torch.nn.functional.one_hot(72 * rgb[:, 0] + rgb[:, 1], 512).float()


@pytest.mark.parametrize("part5", [False, True])
def test_single_rng_order_and_vector_provenance(tmp_path, monkeypatch, part5):
    sample = _sample(tmp_path, monkeypatch, part5=part5)
    expected_draw = PART5_EXPECTED if part5 else EXPECTED
    base = 8000 if part5 else 6000
    root, out = tmp_path / "full", tmp_path / "balanced"
    folder = root / "results/seed-42"
    checkpoint = folder / "A0/final.pt"
    checkpoint.parent.mkdir(parents=True)
    checkpoint.write_bytes(b"toy")

    def encoder(path, seed, arm):
        assert (path, seed, arm) == (folder, 42, "A0")
        return PixelCode()

    monkeypatch.setattr(study.image_train, "SEEDS", (42,))
    monkeypatch.setattr(study.image_fit_data, "_encoder", encoder)
    study.run(root, *sample, out, "cpu", **({"part5": True} if part5 else {}))
    path = out / "seed-42.npz"
    with np.load(path, allow_pickle=False) as arrays:
        assert arrays.files == ["val", "test"]
        for name, expected in expected_draw.items():
            z = arrays[name]
            assert z.shape == (2, 8, 512) and z.dtype == np.float32
            indices = [(s - base) * 72 + np.array(slots) for s, slots in expected]
            np.testing.assert_array_equal(z, np.eye(512)[np.stack(indices)])
    with (out / "audit.csv").open() as stream:
        (row,) = csv.DictReader(stream)
    assert (row["seed"], row["images"], row["checked"]) == ("42", "32", "16")
    assert row["vectors"] == hashlib.sha256(path.read_bytes()).hexdigest()
    assert row["checkpoint"] == hashlib.sha256(checkpoint.read_bytes()).hexdigest()
    assert float(row["max_l2"]) == float(row["max_cosine_abs"]) == 0
    with pytest.raises(FileExistsError):
        study.run(root, *sample, out, "cpu")


@pytest.mark.parametrize(
    "duplicate", [(9, 9), (0, 0), (0, 6), (3, 65)], ids=["pilot", "old", "val", "test"]
)
def test_reject_reencoded_rgb_collisions(tmp_path, monkeypatch, duplicate):
    sample = _sample(tmp_path, monkeypatch, duplicate)
    with pytest.raises(ValueError, match="Duplicate balanced"):
        study.build(*sample)


@pytest.mark.parametrize(
    "duplicate",
    [(9, 9), (1, 1), (3, 2), (1, 10), (0, 6)],
    ids=["pilot", "old-val", "old-test", "new-val", "new-test"],
)
def test_reject_part5_rgb_collisions(tmp_path, monkeypatch, duplicate):
    sample = _sample(tmp_path, monkeypatch, duplicate, part5=True)
    with pytest.raises(ValueError, match="Duplicate balanced"):
        study.build(*sample, part5=True)


def test_part5_keeps_validation_and_reuses_only_400_test_owners(monkeypatch):
    monkeypatch.setattr(study, "pilot_inventory", lambda _: (set(), set()))
    monkeypatch.setattr(metric_panel, "load_panel", lambda _: {})
    groups, fresh, _ = study._part5(None, None)
    old = metric_panel._subjects()
    assert groups["val"] == old["val"]
    assert groups["test"] == sorted(set(range(8000, 10000)) - set(old["val"]))
    assert len(fresh) == 600
    assert set(groups["test"]) - fresh == set(old["test"])


def test_pin_both_source_and_original_manifest(tmp_path, monkeypatch):
    sample = _sample(tmp_path, monkeypatch)
    monkeypatch.setitem(metric_panel.PRIMARY_FINGERPRINTS, "test", "0" * 64)
    with pytest.raises(ValueError, match="original part-4"):
        study.build(*sample)
    monkeypatch.setattr(metric_panel, "PRIMARY_SHA256", "0" * 64)
    with pytest.raises(ValueError, match="SHA-256"):
        study.build(*sample)
