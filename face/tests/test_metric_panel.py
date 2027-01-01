"""Check the asymmetric draw using generated PNGs only."""

import hashlib
import io
import json
import sys
import zipfile

import pytest
from PIL import Image

from face.studies import image_five_panel, image_panel
from face.studies import metric_panel as panel


def test_real_ranges_are_disjoint_and_test_is_the_entire_reserve():
    groups = panel._subjects()
    assert panel.SEED == 7820 and panel.VIEWS == 10
    assert panel.SIZES == {"val": 1000, "test": 400}
    assert len(set(groups["val"])) == 1000
    assert set(groups["val"]) <= set(range(8000, 9600))
    assert groups["val"][:5] == [8002, 8003, 8005, 8006, 8008]
    assert groups["test"] == list(range(9600, 10000))


def _archive(path, subjects):
    with zipfile.ZipFile(path, "w") as archive:
        for subject in subjects:
            archive.writestr(f"{subject}/", b"")
            for index in range(72):
                image = Image.new("RGB", (112, 112), (*divmod(subject, 256), index))
                buffer = io.BytesIO()
                image.save(buffer, "PNG")
                archive.writestr(f"{subject}/{index}.png", buffer.getvalue())


def _pin(archive, monkeypatch):
    monkeypatch.setattr(panel, "ARCHIVE_SIZE", archive.stat().st_size)
    monkeypatch.setattr(
        panel, "SHA256", hashlib.sha256(archive.read_bytes()).hexdigest()
    )


@pytest.fixture
def sample(tmp_path, monkeypatch):
    pilot, primary = tmp_path / "pilot", tmp_path / "primary"
    monkeypatch.setattr(image_panel, "PER_SPLIT", 1)
    monkeypatch.setattr(image_panel, "pilot_inventory", lambda _: (set(), set()))
    monkeypatch.setattr(image_five_panel, "pilot_inventory", lambda _: (set(), set()))
    old = tmp_path / image_panel.ARCHIVE
    _archive(old, range(6000, 6002))
    manifest = image_panel.prepare(old, pilot, primary)
    monkeypatch.setattr(panel, "PRIMARY_SIZE", manifest["archive_bytes"])
    monkeypatch.setattr(panel, "PRIMARY_SHA256", manifest["sha256"])
    monkeypatch.setattr(
        panel,
        "PRIMARY_FINGERPRINTS",
        {k: r["fingerprint"] for k, r in manifest["splits"].items()},
    )
    monkeypatch.setattr(panel, "VAL_POOL", range(8000, 8003))
    monkeypatch.setattr(panel, "TEST_POOL", range(9600, 9601))
    monkeypatch.setattr(panel, "SIZES", {"val": 2, "test": 1})
    archive = tmp_path / panel.ARCHIVE
    _archive(archive, [8000, 8001, 8002, 9600])
    _pin(archive, monkeypatch)
    return archive, pilot, primary, tmp_path / "metric"


def test_cli_and_reload_asymmetric_draw(sample, monkeypatch, capsys):
    args = ["metric_panel"]
    for key, path in zip(("archive", "pilot", "primary", "out"), sample, strict=True):
        args.extend(["--" + key, str(path)])
    monkeypatch.setattr(sys, "argv", args)
    panel.main()
    archive, _, _, out = sample
    manifest = json.loads(capsys.readouterr().out)
    assert manifest == json.loads((out / "manifest.json").read_text())
    assert manifest["archive_images"] == 288
    assert manifest["primary_images_checked"] == 20
    with pytest.raises(FileExistsError):
        panel.prepare(*sample)
    archive.unlink()
    data = panel.load_panel(out)
    assert data["val"].labels == [0] * 10 + [1] * 10
    assert data["test"].labels == [2] * 10
    assert [p.parent.name for p in data["val"].paths[::10]] == ["8001", "8002"]
    assert {p.parent.name for p in data["test"].paths} == {"9600"}
    assert sorted(int(p.stem) for p in data["test"].paths) == [
        1,
        14,
        29,
        30,
        41,
        52,
        53,
        58,
        63,
        70,
    ]
    for key, split in data.items():
        assert not split.flip and not split.resize and split.cache is not None
        assert manifest["splits"][key]["fingerprint"] == split.fingerprint
        assert manifest["splits"][key]["identities"] == panel.SIZES[key]


@pytest.mark.parametrize(
    "defect", ["size", "sha", "member", "crc", "primary", "id", "pixels"]
)
def test_bad_input_never_publishes(sample, monkeypatch, defect):
    archive, _, primary, out = sample
    if defect == "size":
        monkeypatch.setattr(panel, "ARCHIVE_SIZE", 1)
    elif defect == "sha":
        monkeypatch.setattr(panel, "SHA256", "0" * 64)
    elif defect == "member":
        with zipfile.ZipFile(archive, "a") as f:
            f.writestr("8000/72.png", b"")
        _pin(archive, monkeypatch)
    elif defect == "crc":
        with zipfile.ZipFile(archive) as f:
            payload = f.read("8000/0.png")  # Even an unselected subject is checked.
        archive.write_bytes(archive.read_bytes().replace(payload, b"!" + payload[1:]))
        _pin(archive, monkeypatch)
    elif defect == "primary":
        path = primary / "manifest.json"
        manifest = json.loads(path.read_text())
        manifest["splits"]["test"]["fingerprint"] = "0" * 64
        path.write_text(json.dumps(manifest))
    elif defect == "id":
        monkeypatch.setattr(
            image_five_panel, "pilot_inventory", lambda _: ({"9600"}, set())
        )
    else:
        image = Image.new("RGB", (112, 112), (*divmod(9600, 256), 1))
        digest = hashlib.sha256(image.tobytes()).digest()
        monkeypatch.setattr(
            image_five_panel, "pilot_inventory", lambda _: (set(), {digest})
        )
    with pytest.raises(ValueError):
        panel.prepare(*sample)
    assert not out.exists() and not list(out.parent.glob("metric-*"))


@pytest.mark.parametrize("defect", ["pixels", "overlap", "count", "seed"])
def test_loader_rechecks_both_splits_and_manifest(sample, defect):
    manifest = panel.prepare(*sample)
    out = sample[-1]
    photo = out / "test/9600/1.png"
    if defect == "pixels":
        Image.new("RGB", (112, 112), "white").save(photo)
    elif defect == "overlap":
        photo.write_bytes((out / "val/8001/1.png").read_bytes())
    elif defect == "count":
        manifest["splits"]["test"]["identities"] = 2
    else:
        manifest["seed"] = 2029
    (out / "manifest.json").write_text(json.dumps(manifest))
    with pytest.raises(ValueError, match="fingerprint|Duplicate RGB|manifest"):
        panel.load_panel(out)
