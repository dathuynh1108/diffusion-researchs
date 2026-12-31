"""Synthetic checks for signed proxy summaries and role separation."""

import numpy as np
import pytest

from face.studies.motion_proxy import detection, ranks, separation, series, spearman


def test_midrank_ties_and_undefined_correlations():
    np.testing.assert_array_equal(ranks([1, 3, 1, 5]), [0.5, 2, 0.5, 3])
    assert spearman([0, 1, 2], [1, 1, 1]) is None
    assert spearman([1, 5, 9], [5, 2, 1]) == pytest.approx(-1)


def test_series_honors_direction_and_counts_only_usable_neighbors():
    x = np.array(
        [
            [[0.5, 0.4], [1, 0], [1, -0.6]],
            [[1, 1], [0, 0], [1, 0]],
        ]
    )
    row = series("synthetic", "all", x, np.array([-10, 0, 10]), -1)
    assert row["complete"] == 1 and row["signed_rhos"] == 2
    assert row["signed_median"] == pytest.approx(-1)
    assert row["side_total"] == row["side_usable"] == 4
    assert row["side_correct"] == 3
    assert row["side_usable_005"] == row["side_correct_005"] == 3
    assert row["adjacent_usable"] == row["adjacent_correct"] == 2
    assert row["magnitude_rhos"] == 1
    empty = detection("synthetic", "none", np.zeros((5, 2)))
    assert empty["yield"] == 0 and empty["absolute_p50"] == ""


def test_cfp_unique_role_auc_includes_half_ties_and_keeps_failures_separate():
    pairs = np.array([[[[0, 1], [1, 0]]], [[[0, 2], [0, 3]]]])
    x = np.array([[1, -0.1], [1, 0.2], [1, -0.2], [0, 0]])
    (front, profile), cuts = separation(x, pairs)
    assert front["images"] == 2 and profile["yield"] == 0.5
    assert cuts[0]["usable_auc"] == 0.75
    cut = next(row for row in cuts if row["threshold"] == 0.2)
    assert cut["frontal_above_or_equal"] == cut["profile_above_or_equal"] == 1
    pairs[1, 0, 0, 1] = 0
    with pytest.raises(ValueError, match="Overlapping"):
        separation(x, pairs)
