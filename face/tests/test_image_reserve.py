"""Exercise the second five-view draw on generated RGB images only."""

import hashlib
import io
import json
import random
import sys
import zipfile

import numpy as np
import pytest
import torch
from PIL import Image

from face.data import _Folder
from face.studies import image_extract
from face.studies import image_five_panel as five
from face.studies import image_reserve as reserve


def test_draw_continues_the_original_permutation():
    subjects = list(range(100000, 133333))
    random.Random(2030).shuffle(subjects)
    assert reserve.PER_SPLIT == 2000 and reserve.VIEWS == 5
    groups = reserve._subjects()
    assert groups == {
        "val": sorted(subjects[4000:6000]),
        "test": sorted(subjects[6000:8000]),
    }
    original = five._subjects()
    assert len(set().union(*original.values(), *groups.values())) == 8000


def _png(owner, slot):
    buffer = io.BytesIO()
    Image.new("RGB", (112, 112), (owner, slot, 30)).save(buffer, "PNG")
    return buffer.getvalue()


def _sample(tmp_path, monkeypatch, *, duplicate_of=None):
    archive, pilot, primary, first, out = (
        tmp_path / name
        for name in (five.ARCHIVE, "pilot", "primary", "five", "reserve")
    )
    monkeypatch.setattr(five, "SUBJECTS", range(100000, 100012))
    monkeypatch.setattr(five, "PER_SPLIT", 2)
    monkeypatch.setattr(reserve, "PER_SPLIT", 2)
    with zipfile.ZipFile(archive, "w") as source:
        for owner, subject in enumerate(five.SUBJECTS):
            for slot in range(5):
                color = owner
                if owner == 3 and slot == 4 and duplicate_of is not None:
                    color = duplicate_of
                source.writestr(f"{subject}/{slot}.png", _png(color, slot))
    sha = hashlib.sha256(archive.read_bytes()).hexdigest()
    monkeypatch.setattr(five, "ARCHIVE_SIZE", archive.stat().st_size)
    monkeypatch.setattr(reserve, "ARCHIVE_SHA256", sha)
    pilot_rgb = Image.new("RGB", (112, 112), (90, 4, 30)).tobytes()
    monkeypatch.setattr(
        five, "pilot_inventory", lambda _: ({"0"}, {hashlib.sha256(pilot_rgb).digest()})
    )
    monkeypatch.setattr(five.image_panel, "PER_SPLIT", 1)
    monkeypatch.setattr(five.image_panel, "VIEWS", 1)
    for i, name in enumerate(("val", "test")):
        directory = primary / name / str(6000 + i)
        directory.mkdir(parents=True)
        (directory / "4.png").write_bytes(_png(91 + i, 4))

    def load_primary(root):
        assert root == primary
        return {
            name: _Folder(root / name, i, False, False, set(), set(), cache_rgb=True)
            for i, name in enumerate(("val", "test"))
        }

    monkeypatch.setattr(five.image_panel, "load_panel", load_primary)
    five.prepare(archive, pilot, primary, first, sha)
    return archive, pilot, primary, first, out


def test_cli_load_and_publish(tmp_path, monkeypatch, capsys):
    sample = _sample(tmp_path, monkeypatch)
    archive, _, _, first, out = sample
    argv = ["image_reserve"]
    for option, path in zip(
        ("archive", "pilot", "primary", "five-dir", "out"), sample, strict=True
    ):
        argv.extend(["--" + option, str(path)])
    monkeypatch.setattr(sys, "argv", argv)
    reserve.main()
    manifest = json.loads((out / "manifest.json").read_text())
    assert manifest == json.loads(capsys.readouterr().out)
    assert manifest["sha256"] == hashlib.sha256(archive.read_bytes()).hexdigest()
    assert manifest["subject_slices"] == {"val": [4, 6], "test": [6, 8]}
    assert manifest["five_identities_checked"] == 4
    assert manifest["five_images_checked"] == 20
    assert manifest["identity_overlap"] == manifest["decoded_rgb_overlap"] == 0
    with pytest.raises(FileExistsError):
        reserve.prepare(*sample)
    with pytest.raises(ValueError, match="manifest"):
        reserve.load_panel(first)
    archive.unlink()
    first.rename(tmp_path / "original")
    panel = reserve.load_panel(out)
    for name, subjects, offset in (
        ("val", [100009, 100010], 0),
        ("test", [100000, 100003], 2),
    ):
        data = panel[name]
        assert data.labels == [offset] * 5 + [offset + 1] * 5
        assert data.paths == [
            out / name / str(owner) / f"{i}.png" for owner in subjects for i in range(5)
        ]
        assert len(data.cache) == 10 and not data.flip and not data.resize
        assert manifest["splits"][name]["fingerprint"] == data.fingerprint

    class Tiny(torch.nn.Module):
        def forward(self, x):
            rgb = torch.nn.functional.pad(x[:, :, 0, 0], (0, 509))
            return torch.nn.functional.normalize(rgb, dim=1)

    vectors = tmp_path / "vectors"
    image_extract.publish(
        {"toy": Tiny()}, out, vectors, 42, torch.device("cpu"), reserve
    )
    with np.load(vectors / "seed-42/toy.npz", allow_pickle=False) as result:
        for name, data in panel.items():
            assert result[name].shape == (2, 5, 512)
            expected = Tiny()(torch.stack([data[i][0] for i in range(10)]))
            np.testing.assert_allclose(result[name].reshape(10, 512), expected.numpy())


@pytest.mark.parametrize(
    "owner",
    [90, 92, 7, 1, 9, 0],
    ids=["pilot", "primary", "first-val", "first-test", "reserve-val", "reserve-test"],
)
def test_duplicate_pixels_across_every_cohort(tmp_path, monkeypatch, owner):
    sample = _sample(tmp_path, monkeypatch, duplicate_of=owner)
    with pytest.raises(ValueError, match="Duplicate RGB"):
        reserve.prepare(*sample)
    assert not sample[-1].exists() and not list(tmp_path.glob("reserve-*"))


@pytest.mark.parametrize(
    "issue", ["sha", "crc", "first_sha", "first_pixels", "pilot_id", "primary_id"]
)
def test_reference_integrity_before_publication(tmp_path, monkeypatch, issue):
    sample = _sample(tmp_path, monkeypatch)
    archive, _, primary, first, out = sample
    if issue == "sha":
        monkeypatch.setattr(reserve, "ARCHIVE_SHA256", "0" * 64)
    elif issue == "crc":
        # Owner 4 is outside both panels. All members must still pass the CRC check.
        image = _png(4, 0)
        raw = archive.read_bytes().replace(image, b"!" + image[1:])
        archive.write_bytes(raw)
        monkeypatch.setattr(reserve, "ARCHIVE_SHA256", hashlib.sha256(raw).hexdigest())
    elif issue == "first_sha":
        path = first / "manifest.json"
        manifest = json.loads(path.read_text())
        manifest["sha256"] = "0" * 64
        path.write_text(json.dumps(manifest))
    elif issue == "first_pixels":
        (first / "val/100007/0.png").write_bytes(_png(100, 0))
    elif issue == "pilot_id":
        monkeypatch.setattr(five, "pilot_inventory", lambda _: ({"100003"}, set()))
    else:
        (primary / "test/6001").rename(primary / "test/100003")
    with pytest.raises(
        ValueError, match="SHA-256|CRC|manifest|fingerprint|Duplicate identity"
    ):
        reserve.prepare(*sample)
    assert not out.exists() and not list(tmp_path.glob("reserve-*"))


@pytest.mark.parametrize("owner", [100002, 100009], ids=["first", "reserve-val"])
def test_shared_identity_inventory(tmp_path, monkeypatch, owner):
    sample = _sample(tmp_path, monkeypatch)
    groups = reserve._subjects()
    groups["test"] = [100000, owner]
    monkeypatch.setattr(reserve, "_subjects", lambda: groups)
    with pytest.raises(ValueError, match="Duplicate identity"):
        reserve.prepare(*sample)
    assert not sample[-1].exists()


@pytest.mark.parametrize("issue", ["metadata", "slot", "pixels", "duplicate"])
def test_reserve_rechecks_saved_panel(tmp_path, monkeypatch, issue):
    sample = _sample(tmp_path, monkeypatch)
    manifest = reserve.prepare(*sample)
    out = sample[-1]
    path = out / "test/100003/4.png"
    if issue == "metadata":
        manifest["subject_slices"]["test"][0] = 0
        (out / "manifest.json").write_text(json.dumps(manifest))
    elif issue == "slot":
        path.rename(path.with_name("5.png"))
    elif issue == "pixels":
        path.write_bytes(_png(100, 4))
    else:
        path.write_bytes((out / "val/100009/4.png").read_bytes())
    with pytest.raises(ValueError, match="manifest|subjects|fingerprint|Duplicate RGB"):
        reserve.load_panel(out)
