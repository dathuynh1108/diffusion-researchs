"""Test the FEI probe with synthetic landmarks, no model or dataset dependency."""

import numpy as np
import pytest

from face.studies import pose_fei as fei


def test_numeric_grid_and_untrusted_paths(tmp_path):
    assert fei.position("1-01.jpg") == (0, 0)
    assert fei.position("200-14.jpg") == (199, 13)
    for name in ("0-01.jpg", "201-03.jpg", "2-15.jpg", "../1-01.jpg", "1-01.jpg.exe"):
        with pytest.raises(ValueError, match="member"):
            fei.position(name)
    archive = tmp_path / "example.zip"
    archive.write_bytes(b"bad")
    with pytest.raises(ValueError, match="checksum"):
        fei.verified(archive, fei.BUFFALO)


@pytest.mark.parametrize("level", [0, 1, 2])
def test_scrfd_second_anchor_and_stride(level):
    outputs = [
        np.zeros((2 * (640 // stride) ** 2, cols), dtype=np.float32)
        for cols in (1, 4, 10)
        for stride in (8, 16, 32)
    ]
    assert fei.detect(outputs) == (0, None)
    stride = 8 << level
    index = (640 // stride * 5 + 2) * 2 + 1
    outputs[level][index] = 0.5
    outputs[level + 6][index] = np.tile([0.5, -1], 5)
    confidence, landmarks = fei.detect(outputs)
    assert confidence == 0.5
    np.testing.assert_allclose(landmarks, np.tile([2.5, 4], (5, 1)) * stride)


def test_similarity_alignment_and_signed_proxy():
    points = fei.TEMPLATE @ np.array([[3, -4], [4, 3]]) + [17, 300]
    matrix, _ = fei.geometry(points)
    np.testing.assert_allclose(points @ matrix[:, :2].T + matrix[:, 2], fei.TEMPLATE)
    points[:3] = [[0, 0], [4, 0], [3, 4]]
    assert fei.geometry(points)[1] == pytest.approx(0.25)
    points[2, 0] = 1
    assert fei.geometry(points)[1] == pytest.approx(-0.25)
    with pytest.raises(ValueError, match="landmarks"):
        fei.geometry(np.zeros((5, 2)))


def test_failed_detections_excluded_from_orientation():
    stats = fei.summarize(np.array([[0.45, 0], [0.7, -1]]))
    assert stats["accepted"] == stats["failed"] == 1
    assert stats["proxy_q10_median_q90"] == [-1, -1, -1]
    assert fei.summarize(np.zeros((3, 2)))["proxy_q10_median_q90"] == []
