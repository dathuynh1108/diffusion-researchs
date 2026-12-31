"""Tiny in-memory source images for the reserved DigiFace protocol."""

import hashlib
import io
import json
import random
import zipfile

import pytest
from PIL import Image

from face.studies import prepare_confirm as study


@pytest.fixture
def cohort(tmp_path, monkeypatch):
    archive = tmp_path / "archives" / study.ARCHIVE
    archive.parent.mkdir()
    subjects = list(range(4000, 4004))
    random.Random(2028).shuffle(subjects)
    fingerprints = {}
    first_rgb = None
    with zipfile.ZipFile(archive, "w") as output:
        for split, offset in (("val", 3000), ("test", 4000)):
            group = subjects[:2] if split == "val" else subjects[2:]
            digest = hashlib.sha256(f"aligned-v1:{offset}:False:False".encode())
            for subject in sorted(group):
                rng = random.Random(f"2028:{subject}")
                blocks = list(range(4))
                rng.shuffle(blocks)
                chosen = []
                for j, block in enumerate(blocks):
                    indexes = list(range(18 * block, 18 * (block + 1)))
                    rng.shuffle(indexes)
                    chosen.extend(indexes[: 3 if j < 2 else 2])
                for i in sorted(range(72), key=lambda k: f"{k}.png"):
                    path = f"{subject}/{i}.png"
                    image = Image.new("RGB", (112, 112), (subject - 4000, i, 92))
                    buffer = io.BytesIO()
                    image.save(buffer, "PNG")
                    output.writestr(path, buffer.getvalue())
                    if i not in chosen:
                        continue
                    pixels = hashlib.sha256(image.tobytes()).digest()
                    first_rgb = first_rgb or pixels
                    digest.update(path.encode() + b"\0" + pixels)
            fingerprints[split] = digest.hexdigest()
    monkeypatch.setattr(study, "SIZE", archive.stat().st_size)
    monkeypatch.setattr(study, "SHA256", hashlib.sha256(archive.read_bytes()).hexdigest())
    monkeypatch.setattr(study, "PER_SPLIT", 2)
    monkeypatch.setattr(study, "CONFIRM_FINGERPRINTS", fingerprints)
    monkeypatch.setattr(study, "_prior_inventory", lambda *_: (set(), set()))
    return archive, subjects, first_rgb


def test_confirm_identity_split_loader_and_tamper_detection(tmp_path, cohort):
    _, subjects, _ = cohort
    dest = tmp_path / "result"
    manifest = study.prepare(tmp_path, tmp_path, tmp_path, dest)
    data = study.confirm_splits(dest)
    assert manifest["seed"] == 2028
    for name, expected in (("val", subjects[:2]), ("test", subjects[2:])):
        ds = data[name]
        assert {int(path.parent.name) for path in ds.paths} == set(expected)
        assert len(ds) == 20 and ds.cache is not None and not ds.flip
    assert not set(data["val"].labels).intersection(data["test"].labels)
    with pytest.raises(FileExistsError):
        study.prepare(tmp_path, tmp_path, tmp_path, dest)
    Image.new("RGB", (112, 112), "green").save(data["test"].paths[0])
    with pytest.raises(ValueError, match="test fingerprint"):
        study.confirm_splits(dest)
    manifest["identity_overlap"] = 1
    (dest / "manifest.json").write_text(json.dumps(manifest))
    with pytest.raises(ValueError, match="manifest"):
        study.confirm_splits(dest)


@pytest.mark.parametrize("reason", ["pixel", "identity", "archive", "fingerprint"])
def test_reject_bad_inventory_without_publishing(tmp_path, cohort, monkeypatch, reason):
    _, subjects, first_rgb = cohort
    dest = tmp_path / "output"
    if reason == "pixel":
        monkeypatch.setattr(study, "_prior_inventory", lambda *_: (set(), {first_rgb}))
        message = "Duplicate decoded"
    elif reason == "identity":
        monkeypatch.setattr(study, "_prior_inventory", lambda *_: ({str(subjects[0])}, set()))
        message = "Duplicate identity"
    elif reason == "archive":
        monkeypatch.setattr(study, "SHA256", "0" * 64)
        message = "SHA-256"
    else:
        monkeypatch.setitem(study.CONFIRM_FINGERPRINTS, "test", "0" * 64)
        message = "test fingerprint"
    with pytest.raises(ValueError, match=message):
        study.prepare(tmp_path, tmp_path, tmp_path, dest)
    assert not dest.exists()
    assert not list(tmp_path.glob("output-*"))
