"""Test the MUCT reader with local synthetic tar members and detector outputs."""

import hashlib
import io
import tarfile

import numpy as np
import pytest
from PIL import Image

from face.studies import camera_data as camera


def test_key_ignores_optional_suffix_only():
    assert camera._key("jpg/i002re-x7.jpg", "e") == (2, "r")
    assert camera._key("jpg/i002ra.jpg", "a") == (2, "r")
    for name in ("../i002ra.jpg", "jpg/i002rb.jpg", "jpg/i002ra-a.jpg.exe"):
        with pytest.raises(ValueError, match="camera member"):
            camera._key(name, "a")


def _toy(tmp_path, monkeypatch, issue=None):
    folder = tmp_path / "muct"
    folder.mkdir()
    archives = {}
    for col, letter in enumerate("abcde"):
        keys = [(2, "y"), (1, "r"), (1, "z"), (2, "w"), (1, "q")]
        if letter == "e" and issue == "mismatch":
            keys[1] = (1, "s")
        if letter == "e" and issue == "position":
            keys[1] = (1, "q")
        path = folder / f"muct-{letter}-jpg-v1.tar.gz"
        with tarfile.open(path, "w:gz") as source:
            for j in reversed(range(5)) if col % 2 else range(5):
                person, light = keys[j]
                suffix = "-z3" if col == 4 else "-xy"
                member = tarfile.TarInfo(
                    f"jpg/i{person:03d}{light}{letter}{suffix}.jpg"
                )
                code = 10 * j + col
                if issue == "pixels" and col == 4 and j == 1:
                    code = 10  # Duplicate among the unselected middle lights.
                member.size = 1
                source.addfile(member, io.BytesIO(bytes([code])))
        archives[letter] = hashlib.sha256(path.read_bytes()).hexdigest()
    if issue == "checksum":
        archives["a"] = "0" * 64
    monkeypatch.setattr(camera, "ARCHIVES", archives)
    monkeypatch.setattr(camera, "PER_CAMERA", 5)
    monkeypatch.setattr(camera, "SUBJECTS", 2)

    def frame(raw, selected, detector, recognizer):
        code = raw[0]
        if not selected:
            assert 10 <= code <= 14
            return raw, None, None, None
        if code == 4:
            return raw, 0.49, None, None
        z = np.zeros(512, dtype=np.float32)
        z[code] = 1
        return raw, 0.5, np.full((112, 112, 3), code, np.uint8), z

    monkeypatch.setattr(camera, "_frame", frame)


def test_selected_endpoints_and_complete_rows(tmp_path, monkeypatch):
    _toy(tmp_path, monkeypatch)
    crops, vectors, audit = camera._extract(tmp_path, None, None)
    assert crops.shape == (1, 2, 5, 112, 112, 3) and crops.dtype == np.uint8
    assert vectors.shape == (1, 2, 5, 512) and vectors.dtype == np.float32
    expected = np.array([[40, 41, 42, 43, 44], [20, 21, 22, 23, 24]])
    np.testing.assert_array_equal(crops[0, :, :, 0, 0, 0], expected)
    np.testing.assert_array_equal(vectors[0].argmax(-1), expected)
    assert audit["source_images"] == 25 and audit["selected_images"] == 20
    assert audit["failed_detections"] == audit["excluded_subjects"] == 1
    assert audit["failures_by_light_camera"] == [[0] * 5, [0, 0, 0, 0, 1]]
    assert audit["retained_images"] == 10


@pytest.mark.parametrize(
    "issue, error",
    [
        ("position", "position"),
        ("mismatch", "keys disagree"),
        ("pixels", "Duplicate decoded"),
        ("checksum", "checksum"),
    ],
)
def test_malformed_panel(tmp_path, monkeypatch, issue, error):
    _toy(tmp_path, monkeypatch, issue)
    with pytest.raises(ValueError, match=error):
        camera._extract(tmp_path, None, None)


@pytest.mark.parametrize("score", [0.49, 0.5])
def test_portrait_padding_color_threshold_and_unit_vector(score):
    pytest.importorskip("cv2")
    stream = io.BytesIO()
    Image.new("RGB", (480, 640), (215, 100, 10)).save(stream, "JPEG")

    class Detector:
        def run(self, _, feed):
            x = feed["input.1"]
            assert x.dtype == np.float32 and x.shape == (1, 3, 640, 640)
            assert np.all(x[:, :, :, 480:] == -127.5 / 128)
            assert x[0, 0, -1, 479] > 0 and x[0, 2, -1, 479] < 0
            outputs = [np.zeros(1, np.float32) for _ in range(9)]
            outputs[0][0] = score
            outputs[6] = camera.pose_fei.TEMPLATE / 8
            return outputs

    class Recognizer:
        def run(self, _, feed):
            assert score >= 0.5
            x = feed["input.1"]
            assert x.shape == (1, 3, 112, 112) and x.dtype == np.float32
            assert x[0, 0, 0, 0] > x[0, 2, 0, 0]
            return [np.ones((1, 512), np.float32)]

    _, confidence, crop, z = camera._frame(
        stream.getvalue(), True, Detector(), Recognizer()
    )
    assert confidence == pytest.approx(score)
    if score < 0.5:
        assert crop is z is None
    else:
        assert crop.shape == (112, 112, 3) and crop.dtype == np.uint8
        assert np.linalg.norm(z) == pytest.approx(1)


def test_existing_output_is_untouched(tmp_path):
    with pytest.raises(FileExistsError):
        camera.run(tmp_path / "absent", tmp_path)
