"""Synthetic checks for Pointing'04 parsing, SCRFD box decoding and metrics."""

import numpy as np
import pytest

from face.studies.pose_detection import (
    localization,
    position,
    proposal,
    rectangle,
    summarize,
)


def test_angle_grid_matches_series_and_frame():
    assert position("Person01/person01140+0-90.jpg") == (1, 1, -90)
    assert position("Person15/person15252+0+90.txt") == (15, 2, 90)
    assert position("Person02/person02146+0+0.jpg") == (2, 1, 0)
    assert position("Person02/person02111-60+60.jpg") is None
    for name in ("Person01/person02140+0-90.jpg", "Person01/person01141+0-90.jpg", "../x"):
        with pytest.raises(ValueError):
            position(name)


def test_label_half_extents_and_basename():
    label = b"view.jpg\n\nFace\n101\n80\n51\n40\n"
    np.testing.assert_array_equal(rectangle(label, "view.jpg"), [75.5, 60, 126.5, 100])
    with pytest.raises(ValueError):
        rectangle(label, "wrong.jpg")


@pytest.mark.parametrize("level", [0, 1, 2])
def test_top_box_maps_left_top_right_bottom_to_original_coordinates(level):
    sizes = [2 * width**2 for width in (80, 40, 20)]
    outputs = [np.zeros((n, 1)) for n in sizes] + [np.zeros((n, 4)) for n in sizes]
    # Anchor 1 of the two at column 9, row 5.
    stride = 8 << level
    idx = 2 * (5 * (640 // stride) + 9) + 1
    outputs[level][idx] = 0.8
    outputs[3 + level][idx] = [1, 2, 3, 4]
    score, box = proposal(outputs)
    assert score == 0.8
    np.testing.assert_allclose(box, np.array([8, 3, 12, 9]) * stride * 0.6)


def test_acceptance_and_localization_have_all_image_denominators():
    box = [0, 0, 20, 20]
    small = [5, 5, 15, 15]
    assert localization(small, box) == (0.25, True)
    assert localization([25, 25, 45, 45], box) == (0, False)
    assert localization([-10, 0, 10, 20], box) == (0.5, True)
    row = summarize(30, [(0.5, box, box), (0.9, small, box), (0.49, box, box)])
    assert row["acceptance_rate"] == row["center_rate"] == 2 / 3
    assert row["iou50_rate"] == 1 / 3
    assert row["accepted_median_iou"] == 0.625
    assert summarize(30, [(0.4, box, box)])["accepted_median_iou"] == ""
