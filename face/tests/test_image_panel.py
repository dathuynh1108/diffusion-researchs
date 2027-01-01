"""DigiFace part-4 panel checks using only generated images and local temporary files."""

import hashlib
import io
import json
import sys
import zipfile

import pytest
from PIL import Image

from face.studies import image_panel as panel


def test_full_subject_assignment():
    groups = panel._subjects()
    assert list(groups) == ["val", "test"]
    assert len(groups["val"]) == len(groups["test"]) == 1000
    assert sorted(groups["val"] + groups["test"]) == list(range(6000, 8000))
    assert {6113, 6942, 6613, 6823, 7704} <= set(groups["val"])
    assert {7959, 6444, 6267, 7559, 6284} <= set(groups["test"])


@pytest.fixture
def sample(tmp_path, monkeypatch):
    monkeypatch.setattr(panel, "PER_SPLIT", 2)
    pilot = tmp_path / "pilot"
    archive = tmp_path / panel.ARCHIVE
    with zipfile.ZipFile(archive, "w") as source:
        for subject in range(6000, 6004):
            if subject % 2 == 0:
                source.writestr(f"{subject}/", b"")
            for i in range(72):
                image = Image.new("RGB", (112, 112), (subject - 6000, i, 7))
                buffer = io.BytesIO()
                image.save(buffer, "PNG")
                source.writestr(f"{subject}/{i}.png", buffer.getvalue())

    def inventory(path):
        assert path == pilot
        return {str(i) for i in range(2000)}, {i.to_bytes(32) for i in range(50800)}

    monkeypatch.setattr(panel, "pilot_inventory", inventory)
    return archive, pilot, tmp_path / "panel"


def test_cli_manifest_draw_and_offsets(sample, monkeypatch, capsys):
    archive, pilot, out = sample
    args = [
        "image_panel",
        "--archive",
        str(archive),
        "--pilot",
        str(pilot),
        "--out",
        str(out),
    ]
    monkeypatch.setattr(sys, "argv", args)
    panel.main()
    manifest = json.loads((out / "manifest.json").read_text())
    assert json.loads(capsys.readouterr().out) == manifest
    assert manifest["sha256"] == hashlib.sha256(archive.read_bytes()).hexdigest()
    assert manifest["archive_bytes"] == archive.stat().st_size
    assert manifest["archive_images"] == 288 and manifest["crc_verified"] is True
    assert manifest["seed"] == 2029
    with pytest.raises(FileExistsError):
        panel.prepare(*sample)
    archive.unlink()
    datasets = panel.load_panel(out)
    assert list(datasets) == ["val", "test"]
    for name, expected in (("val", ["6000", "6002"]), ("test", ["6001", "6003"])):
        data = datasets[name]
        offset = 0 if name == "val" else 2
        assert data.labels == [offset] * 10 + [offset + 1] * 10
        assert [p.parent.name for p in data.paths[::10]] == expected
        assert not data.flip and not data.resize and data.cache is not None
        assert manifest["splits"][name]["fingerprint"] == data.fingerprint
        assert manifest["splits"][name]["first_id"] == offset
    first = datasets["val"].paths[:10]
    assert sorted(int(p.stem) for p in first) == [0, 1, 12, 18, 19, 31, 40, 51, 61, 65]


@pytest.mark.parametrize("issue", ["extra", "duplicate", "missing", "crc"])
def test_reject_invalid_archive_before_extraction(sample, issue):
    archive, _, out = sample
    if issue == "crc":
        # Image 71 is outside the draw. Verifying only the selected files would miss this.
        with zipfile.ZipFile(archive) as source:
            payload = source.read("6000/71.png")
        raw = archive.read_bytes()
        assert raw.count(payload) == 1
        archive.write_bytes(raw.replace(payload, b"!" + payload[1:]))
    elif issue == "missing":
        with zipfile.ZipFile(archive, "w") as source:
            source.writestr("6000/0.png", b"")
    else:
        with zipfile.ZipFile(archive, "a") as source:
            if issue == "duplicate":
                with pytest.warns(UserWarning, match="Duplicate name"):
                    source.writestr("6000/0.png", b"")
            else:
                source.writestr("6000/72.png", b"")
    with pytest.raises(ValueError, match="archive member|Missing|CRC"):
        panel.prepare(*sample)
    assert not out.exists()


@pytest.mark.parametrize("issue", ["identity", "pixel"])
def test_pilot_overlap_never_publishes(sample, monkeypatch, issue):
    _, _, out = sample
    pixels = hashlib.sha256(Image.new("RGB", (112, 112), (1, 1, 7)).tobytes()).digest()
    overlap = ({"6001"}, set()) if issue == "identity" else (set(), {pixels})
    monkeypatch.setattr(panel, "pilot_inventory", lambda _: overlap)
    with pytest.raises(ValueError, match="Duplicate"):
        panel.prepare(*sample)
    assert not out.exists() and not list(out.parent.glob("panel-*"))


@pytest.mark.parametrize(
    "issue", ["seed", "sha256", "offset", "pixels", "overlap", "subject"]
)
def test_load_rejects_tampering(sample, issue):
    _, _, out = sample
    manifest = panel.prepare(*sample)
    if issue == "seed":
        manifest["seed"] = 2028
    elif issue == "sha256":
        manifest["sha256"] = "invalid"
    elif issue == "offset":
        manifest["splits"]["test"]["first_id"] = 0
    elif issue == "pixels":
        Image.new("RGB", (112, 112), "green").save(out / "test/6001/1.png")
    elif issue == "overlap":
        (out / "test/6001/1.png").write_bytes((out / "val/6000/0.png").read_bytes())
    else:
        (out / "test/6001").rename(out / "test/6004")
    (out / "manifest.json").write_text(json.dumps(manifest))
    with pytest.raises(
        ValueError, match="manifest|fingerprint|Duplicate RGB|subject assignment"
    ):
        panel.load_panel(out)
