"""Pgu-Face input contract using only synthetic local images."""

import hashlib
import io
import json
import shutil
import zipfile

import numpy as np
import pytest
from PIL import Image

from face.studies import pgu_input as pgu


def test_v1_order_and_invalid_slots():
    for i, name in enumerate(("im01.jpg", "img 02.jpg", "img03.JPG", "image 04.jpg")):
        assert pgu._position(f"2/{name}") == (1, i)
    for name in (
        "0/img01.jpg",
        "225/img02.jpg",
        "../2/img02.jpg",
        "2/img00.jpg",
        "2/img05.jpg",
        "2/img01.jpg.exe",
    ):
        with pytest.raises(ValueError, match="position"):
            pgu._position(name)


@pytest.mark.parametrize("score", [0.49, 0.5])
def test_frozen_threshold_padding_and_geometry(score):
    pytest.importorskip("cv2")
    rgb = np.zeros((1280, 640, 3), dtype=np.uint8)
    rgb[..., 0] = 224
    rgb[..., 2] = 20
    rgb[40:80, 40:80] = 150

    class Detector:
        def run(self, _, feed):
            x = feed["input.1"]
            assert x.shape == (1, 3, 640, 640)
            assert x[0, 0, -1, 319] > 0 and x[0, 2, -1, 319] < 0
            assert (x[:, :, :, 320:] == -127.5 / 128).all()
            outputs = [np.zeros(1, dtype=np.float32) for _ in range(9)]
            outputs[0][0] = score
            outputs[6] = pgu.pose_fei.TEMPLATE / 16
            return outputs

    actual = pgu._crop(rgb, Detector())
    if score < 0.5:
        assert actual is None
    else:
        np.testing.assert_array_equal(actual, rgb[:112, :112])


def _jpeg(value):
    buf = io.BytesIO()
    Image.new("RGB", (112, 112), (value,) * 3).save(buf, "JPEG")
    return buf.getvalue()


def test_missing_and_repeated_slots(monkeypatch):
    pytest.importorskip("cv2")
    monkeypatch.setattr(pgu, "SUBJECTS", 1)
    monkeypatch.setattr(pgu, "_crop", lambda x, detector: x)
    single = [((0, 0), _jpeg(128))]
    with pytest.raises(ValueError, match="Missing 3"):
        pgu._extract(single, None)
    with pytest.raises(ValueError, match="Duplicate"):
        pgu._extract(single * 2, None)


def test_checksum_and_clobber_guard(tmp_path, monkeypatch):
    monkeypatch.setattr(pgu, "ARCHIVES", {"bad.rar": "0" * 64})
    (tmp_path / "bad.rar").write_bytes(b"invalid")
    with pytest.raises(ValueError, match="checksum"):
        list(pgu._images(tmp_path))
    with pytest.raises(FileExistsError):
        pgu.run(tmp_path / "absent", tmp_path)


def test_all_duplicate_participants_excluded_across_raw_and_aligned_images(monkeypatch):
    pytest.importorskip("cv2")
    monkeypatch.setattr(pgu, "SUBJECTS", 5)

    def crop(x, detector):
        code = int(x[0, 0, 0])
        if code == 1:
            return None
        if code in (9, 11, 13):
            return np.full_like(x, 100)
        return x

    monkeypatch.setattr(pgu, "_crop", crop)
    # First two rows share a failed image. Two other complete rows contain
    # three identical crops even though their source images are different.
    data = [(divmod(i, 4), _jpeg(1 if i == 4 else i + 1)) for i in range(20)]
    arrays, report = pgu._extract(data, None)
    np.testing.assert_array_equal(arrays["complete"], [False, False, True, True, True])
    np.testing.assert_array_equal(arrays["clean"], [False, False, False, False, True])
    assert report["duplicate_people"] == 4
    assert report["dropped_complete_people"] == 2
    assert report["clean_people"] == 1
    assert report["duplicates"]["rgb"]["cross_owner_pairs"] == 1
    assert report["duplicates"]["crops"] == {
        "extra_images": 2,
        "groups": 1,
        "same_owner_pairs": 1,
        "cross_owner_pairs": 2,
        "cross_session_pairs": 2,
    }


@pytest.mark.skipif(shutil.which("bsdtar") is None, reason="bsdtar required")
def test_numeric_order_masks_duplicates_and_saved_hashes(tmp_path, monkeypatch):
    pytest.importorskip("cv2")
    pytest.importorskip("onnxruntime")
    archive = tmp_path / "pgu" / "toy.zip"
    archive.parent.mkdir()
    with zipfile.ZipFile(archive, "w") as source:
        source.writestr("1/info.txt", b"unused")
        for row in (2, 1):
            for view in (4, 2, 1, 3):
                value = 10 * row + view
                if value == 23:
                    value = 11
                source.writestr(f"{row}/img0{view}.jpg", _jpeg(value))
    monkeypatch.setattr(pgu, "ARCHIVES", {archive.name: pgu._sha(archive)})
    monkeypatch.setattr(pgu, "SUBJECTS", 2)
    monkeypatch.setattr(pgu, "_detector", lambda data: None)
    monkeypatch.setattr(
        pgu, "_crop", lambda x, detector: None if x[0, 0, 0] == 12 else x
    )
    out = tmp_path / "result"
    audit = pgu.run(tmp_path, out)
    assert json.loads((out / "metadata.json").read_text()) == audit
    assert audit["source_images"] == 8
    assert (
        audit["duplicate_jpeg"]
        == audit["duplicate_rgb"]
        == audit["duplicate_crops"]
        == 1
    )
    assert audit["failures_by_view"] == [0, 1, 0, 0]
    assert audit["complete_people"] == 1
    crops = np.load(out / "crops.npy", allow_pickle=False)
    assert crops.shape == (2, 4, 112, 112, 3) and crops.dtype == np.uint8
    np.testing.assert_array_equal(
        crops[:, :, 0, 0, 0], [[11, 0, 13, 14], [21, 22, 11, 24]]
    )
    mask = np.load(out / "mask.npy", allow_pickle=False)
    assert mask.dtype == bool
    np.testing.assert_array_equal(mask, crops.any(axis=(2, 3, 4)))
    np.testing.assert_array_equal(np.load(out / "complete.npy"), [False, True])
    np.testing.assert_array_equal(np.load(out / "clean.npy"), [False, False])
    for key in ("crops", "mask", "complete", "clean"):
        path = out / f"{key}.npy"
        assert path.stat().st_mode & 0o077 == 0
        assert (
            hashlib.sha256(path.read_bytes()).hexdigest() == audit[key]["file_sha256"]
        )
