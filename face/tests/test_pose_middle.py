"""Synthetic MUCT camera correspondence and frozen-encoder replay."""

import csv
import hashlib
import json

import numpy as np
import pytest
import torch

from face.studies import pose_middle as middle


class _Toy(torch.nn.Module):
    def forward(self, batch):
        codes = (127.5 * batch[:, 0, 0, 0] + 127.5).round().long()
        return torch.nn.functional.one_hot(codes, 512).float()


@pytest.fixture
def panel(tmp_path, monkeypatch):
    work = tmp_path / "work"
    reference = tmp_path / "published"
    (work / "muct").mkdir(parents=True)
    for root in (work, reference):
        (root / "a0").mkdir(parents=True)
        (root / "a0/audit.csv").write_text("toy")
    monkeypatch.setattr(middle, "_REFERENCE", reference)
    monkeypatch.setattr(middle.camera_data, "SUBJECTS", 4)
    # Row zero has no middle image. Row one misses camera c in the middle.
    lights = {3: "qz", 24: "rsw", 67: "tuv", 92: "qwy"}
    frames = {}
    for col, camera in enumerate("abcde"):
        items = {
            (person, light): 20 * i + 5 * j + col
            for i, (person, letters) in enumerate(lights.items())
            for j, light in enumerate(letters)
        }
        frames[camera] = dict(reversed(items.items())) if col % 2 else items
    codes = np.array([[0, 5], [20, 30], [40, 50], [60, 70]])[:, :, None] + np.arange(5)
    crops = np.broadcast_to(
        codes[..., None, None, None], (4, 2, 5, 112, 112, 3)
    ).astype(np.uint8)
    lookup = np.eye(512, dtype=np.float32)
    mobile = lookup[codes]
    metadata = {"complete_people": 4}
    for key, array in (("crops", crops), ("mobile", mobile)):
        path = work / "muct" / f"{key}.npy"
        np.save(path, array)
        metadata[key] = {"file_sha256": hashlib.sha256(path.read_bytes()).hexdigest()}
    for folder in (work / "muct", reference):
        (folder / "metadata.json").write_text(json.dumps(metadata))

    def frame(raw, selected, detector, recognizer):
        assert selected
        if raw == 27:
            return raw, 0.49, None, None
        crop = np.full((112, 112, 3), raw, np.uint8)
        if raw // 5 in (5, 9, 13):
            # Only horizontal reflection moves this middle-light marker to (0, 0).
            crop[0, -1, 0] += 100
        return raw, 0.50, crop, lookup[raw]

    def encoder(folder, seed, arm):
        assert folder.name == f"seed-{seed}" and arm == "A0"
        (folder / arm).mkdir(parents=True, exist_ok=True)
        (folder / arm / "final.pt").write_bytes(bytes([seed]))
        return _Toy()

    monkeypatch.setattr(middle.camera_data, "_read", lambda data, c: frames[c])
    monkeypatch.setattr(middle.camera_data, "_frame", frame)
    monkeypatch.setattr(middle, "_sessions", lambda data: (None, None))
    monkeypatch.setattr(middle.image_fit_data, "_encoder", encoder)
    monkeypatch.setattr(middle.camera_study, "_panel", lambda *args: mobile)
    return work, frames, mobile


def test_flip_preserves_middle_and_replays_both_orientations(panel, tmp_path):
    work, _, _ = panel
    args = tmp_path, tmp_path, work, torch.device("cpu")
    middle.run(*args)
    original, reflected = work / "middle", work / "middle-flip"
    before = {p.name: p.read_bytes() for p in original.iterdir()}
    middle.run(*args, flip=True)
    assert before == {p.name: p.read_bytes() for p in original.iterdir()}
    with (
        (original / "audit.csv").open() as source,
        (reflected / "audit.csv").open() as new,
    ):
        pairs = list(zip(csv.DictReader(source), csv.DictReader(new), strict=True))
    assert len(pairs) == 4 and len(list(reflected.iterdir())) == 5
    for old, row in pairs:
        assert old.items() <= row.items()
        assert row["flip_checked"] == "8" and float(row["flip_max_l2"]) == 0
        path = reflected / f"seed-{row['seed']}-flip.npy"
        assert path.stat().st_mode & 0o077 == 0
        assert row["flipped"] == hashlib.sha256(path.read_bytes()).hexdigest()
        codes = np.array([[145], [165]]) + np.arange(5)
        np.testing.assert_array_equal(np.load(path), np.eye(512)[codes])
    with pytest.raises(FileExistsError):
        middle.run(*args, flip=True)


@pytest.mark.parametrize("fault", ["owners", "mobile", "seed-43", "audit", "flip"])
def test_flip_rejects_mismatched_sources_or_replay(panel, tmp_path, monkeypatch, fault):
    work, _, _ = panel
    args = tmp_path, tmp_path, work, torch.device("cpu")
    middle.run(*args)
    source = work / "middle"
    if fault == "flip":
        encode = middle.metric_encode._encode

        def wrong_flip(model, images, device):
            z = encode(model, images, device)
            return z[::-1].copy() if images[0, 0, 0, 0, 0] >= 100 else z

        monkeypatch.setattr(middle.metric_encode, "_encode", wrong_flip)
    elif fault == "audit":
        path = source / "audit.csv"
        digest = hashlib.sha256((source / "seed-43.npy").read_bytes()).hexdigest()
        path.write_text(path.read_text().replace(digest, "0" * 64))
    else:
        path = source / f"{fault}.npy"
        np.save(path, np.load(path)[::-1])
    with pytest.raises(ValueError, match="mismatch|tolerance|replay"):
        middle.run(*args, flip=True)
    assert not (work / "middle-flip").exists() and not list(work.glob(".middle-*"))


def test_full_owner_coordinates_survive_partial_detection(panel, tmp_path):
    work, _, _ = panel
    middle.run(tmp_path, tmp_path, work, torch.device("cpu"))
    out = work / "middle"
    assert not (out / "crops.npy").exists()
    np.testing.assert_array_equal(np.load(out / "owners.npy"), [2, 3])
    codes = np.array([[45], [65]]) + np.arange(5)
    with (out / "audit.csv").open() as file:
        rows = list(csv.DictReader(file))
    assert [int(r["seed"]) for r in rows] == [42, 43, 44, 45]
    for row in rows:
        assert row["endpoint_images_exact"] == "40"
        assert row["middle_candidates"] == "3"
        assert row["source_images"] == "55" and row["images"] == "10"
        assert row["failed_detections"] == row["excluded_incomplete"] == "1"
        assert row["complete_people"] == "2"
        assert float(row["max_l2"]) == 0
        for name, key in (
            ("owners", "owners"),
            ("mobile", "mobile"),
            ("seed-" + row["seed"], "vectors"),
        ):
            path = out / f"{name}.npy"
            assert path.stat().st_mode & 0o077 == 0
            assert hashlib.sha256(path.read_bytes()).hexdigest() == row[key]
            if name != "owners":
                vectors = np.load(path)
                assert vectors.dtype == np.float32
                np.testing.assert_array_equal(vectors, np.eye(512)[codes])
    with pytest.raises(FileExistsError):
        middle.run(tmp_path, tmp_path, work, torch.device("cpu"))


@pytest.mark.parametrize(
    "fault,message",
    [
        ("camera", "keys disagree"),
        ("pixels", "Duplicate decoded"),
        ("endpoint", "endpoint crop"),
        ("a0", "A0 endpoint replay"),
        ("metadata", "provenance"),
        ("cache", "cache changed"),
    ],
)
def test_mismatch_never_publishes(panel, tmp_path, fault, message):
    work, frames, mobile = panel
    if fault == "camera":
        frames["e"][67, "w"] = frames["e"].pop((67, "u"))
    elif fault == "pixels":
        frames["e"][67, "u"] = frames["a"][3, "q"]
    elif fault == "endpoint":
        # Even a two-light person's endpoint must match before selecting rows.
        frames["e"][3, "z"] = 120
    elif fault == "a0":
        mobile[1] = mobile[2]
    elif fault == "metadata":
        (work / "a0/audit.csv").write_text("modified")
    else:
        (work / "muct/crops.npy").write_bytes(b"bad")
    with pytest.raises(ValueError, match=message):
        middle.run(tmp_path, tmp_path, work, torch.device("cpu"))
    assert not (work / "middle").exists() and not list(work.glob(".middle-*"))
