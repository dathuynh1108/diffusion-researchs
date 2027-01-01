"""Five-view panel checks with synthetic PNGs, archives and reference splits."""

import hashlib
import io
import json
import sys
import zipfile

import pytest
from PIL import Image

from face.data import _Folder
from face.studies import image_five_panel as five


def test_locked_draw():
    groups = five._subjects()
    assert len(five.SUBJECTS) == 33333
    assert all(
        len(group) == 2000 and group == sorted(group) for group in groups.values()
    )
    assert len(set(groups["val"] + groups["test"])) == 4000
    assert {122369, 116411, 114671, 105098, 112877} <= set(groups["val"])
    assert {124023, 112470, 130746, 115105, 129531} <= set(groups["test"])


def png(owner, slot):
    buffer = io.BytesIO()
    Image.new("RGB", (112, 112), (owner, slot, 13)).save(buffer, "PNG")
    return buffer.getvalue()


def digest(archive):
    return hashlib.sha256(archive.read_bytes()).hexdigest()


@pytest.fixture
def sample(tmp_path, monkeypatch):
    archive, pilot, primary, out = (
        tmp_path / s for s in (five.ARCHIVE, "pilot", "p4", "panel")
    )
    monkeypatch.setattr(five, "SUBJECTS", range(100000, 100006))
    monkeypatch.setattr(five, "PER_SPLIT", 2)
    with zipfile.ZipFile(archive, "w") as z:
        for i, subject in enumerate(five.SUBJECTS):
            if i % 2 == 0:
                z.writestr(f"{subject}/", b"")
            for j in range(5):
                z.writestr(f"{subject}/{j}.png", png(i, j))
    monkeypatch.setattr(five, "ARCHIVE_SIZE", archive.stat().st_size)
    monkeypatch.setattr(five, "pilot_inventory", lambda path: ({"0"}, set()))
    monkeypatch.setattr(five.image_panel, "PER_SPLIT", 1)
    monkeypatch.setattr(five.image_panel, "VIEWS", 1)
    for i, name in enumerate(("val", "test")):
        folder = primary / name / str(6000 + i)
        folder.mkdir(parents=True)
        (folder / "0.png").write_bytes(png(90 + i, 0))

    def load(path):
        assert path == primary
        return {
            split: _Folder(path / split, i, False, False, set(), set(), cache_rgb=True)
            for i, split in enumerate(("val", "test"))
        }

    monkeypatch.setattr(five.image_panel, "load_panel", load)
    return archive, pilot, primary, out


def test_prepare_cli_and_load_without_source(sample, monkeypatch, capsys):
    archive, _, _, out = sample
    sha = digest(archive)
    args = ["image_five_panel", "prepare", "--sha256", sha]
    for name, path in zip(("archive", "pilot", "primary", "out"), sample, strict=True):
        args.extend(["--" + name, str(path)])
    monkeypatch.setattr(sys, "argv", args)
    five.main()
    manifest = json.loads((out / "manifest.json").read_text())
    assert json.loads(capsys.readouterr().out) == manifest
    assert manifest["archive_images"] == 30 and manifest["crc_verified"] is True
    assert manifest["sha256"] == sha and manifest["seed"] == 2030
    with pytest.raises(FileExistsError):
        five.prepare(*sample, sha)
    archive.unlink()
    panel = five.load_panel(out)
    for name, owners, offset in (
        ("val", (100000, 100001), 0),
        ("test", (100004, 100005), 2),
    ):
        data = panel[name]
        assert data.labels == [offset] * 5 + [offset + 1] * 5
        assert not data.flip and not data.resize and len(data.cache) == 10
        assert data.paths == [
            out / name / str(s) / f"{i}.png" for s in owners for i in range(5)
        ]
        assert manifest["splits"][name]["fingerprint"] == data.fingerprint


@pytest.mark.parametrize(
    "issue", ["size", "sha", "crc", "missing", "duplicate", "extra", "escape"]
)
def test_invalid_archive_never_opens_reference_panels(sample, monkeypatch, issue):
    archive, _, _, out = sample
    monkeypatch.setattr(five, "pilot_inventory", lambda _: pytest.fail("opened pilot"))
    if issue == "crc":
        # Deliberately corrupt an unselected subject, then recompute the file digest.
        payload = png(3, 4)
        archive.write_bytes(archive.read_bytes().replace(payload, b"!" + payload[1:]))
    elif issue == "missing":
        with zipfile.ZipFile(archive, "w") as z:
            z.writestr("100000/0.png", png(0, 0))
    elif issue in {"duplicate", "extra", "escape"}:
        with zipfile.ZipFile(archive, "a") as z:
            if issue == "duplicate":
                with pytest.warns(UserWarning, match="Duplicate name"):
                    z.writestr("100001/1.png", png(1, 1))
            else:
                z.writestr("../escaped" if issue == "escape" else "100000/5.png", b"")
    monkeypatch.setattr(
        five, "ARCHIVE_SIZE", archive.stat().st_size + (issue == "size")
    )
    sha = "0" * 64 if issue == "sha" else digest(archive)
    with pytest.raises(ValueError, match="size|SHA-256|CRC|Missing|archive member"):
        five.prepare(*sample, sha)
    assert not out.exists() and not (out.parent / "escaped").exists()


@pytest.mark.parametrize(
    "issue", ["pilot_id", "pilot_rgb", "primary_id", "primary_rgb", "within"]
)
def test_overlap_blocks_publication(sample, monkeypatch, issue):
    archive, _, primary, out = sample
    if issue == "pilot_id":
        monkeypatch.setattr(five, "pilot_inventory", lambda _: ({"100005"}, set()))
    elif issue == "pilot_rgb":
        rgb = Image.open(io.BytesIO(png(5, 4))).tobytes()
        monkeypatch.setattr(
            five, "pilot_inventory", lambda _: (set(), {hashlib.sha256(rgb).digest()})
        )
    elif issue == "primary_id":
        (primary / "test/6001").rename(primary / "test/100005")
    elif issue == "primary_rgb":
        (primary / "test/6001/0.png").write_bytes(png(5, 4))
    else:
        with zipfile.ZipFile(archive, "w") as z:
            for i, subject in enumerate(five.SUBJECTS):
                for j in range(5):
                    z.writestr(f"{subject}/{j}.png", png(1 if i == 5 else i, j))
        monkeypatch.setattr(five, "ARCHIVE_SIZE", archive.stat().st_size)
    with pytest.raises(ValueError, match="Duplicate"):
        five.prepare(*sample, digest(archive))
    assert not out.exists() and not list(out.parent.glob("panel-*"))


@pytest.mark.parametrize("issue", ["seed", "offset", "pixels", "slot", "subject"])
def test_load_rejects_changed_panel(sample, issue):
    archive, _, _, out = sample
    manifest = five.prepare(*sample, digest(archive))
    folder = out / "test/100005"
    if issue == "seed":
        manifest["seed"] = 2029
    elif issue == "offset":
        manifest["splits"]["test"]["first_id"] = 0
    elif issue == "pixels":
        (folder / "4.png").write_bytes(png(7, 7))
    elif issue == "slot":
        (folder / "4.png").rename(folder / "5.png")
    else:
        folder.rename(out / "test/100003")
    (out / "manifest.json").write_text(json.dumps(manifest))
    with pytest.raises(ValueError, match="manifest|fingerprint|subjects"):
        five.load_panel(out)
