"""Checks for score attribution, component sensitivity and calibration transfer."""

import numpy as np
import pytest

from face.studies.axis_profile import (
    concentration,
    deletion_hits,
    exclusions,
    near_cut,
    operating_points,
    transitions,
)


def test_old_cut_and_matched_budget_separate_new_genuine_and_false_positives():
    spread = np.array([[0.51, 0.6, 0.5], [0.4, 0.49, 0.3], [0.1, 0.2, 0.9]])
    full = spread.copy()
    full[1, 0] = 0.7
    full[1, 1] = 0.65
    stats = transitions(operating_points(spread, 6), operating_points(full, 6), full)
    assert stats["cut_lift"] == pytest.approx(0.1)
    assert stats["spread_ta"] == stats["full_ta"] == 2
    assert stats["old_cut_ta"] == 3
    assert stats["spread_fa"] == stats["full_fa"] == 1
    assert stats["old_cut_fa"] == 2
    assert stats["fixed"] == stats["lost"] == 1
    assert stats["new_fa"] == stats["removed_fa"] == 1
    with pytest.raises(ValueError, match="Tied ROC"):
        operating_points(np.ones((3, 3)), 6)


def test_cross_calibration_and_band_ignore_off_block_and_select_before_bonus():
    spread = np.ones((4, 4))
    spread[:2, :2] = [[0.201, 0.1], [0.199, 0.45]]
    spread[2:, 2:] = [[0.5, 0.2], [0.1, 0.5]]
    before = operating_points(spread, 3, 2)
    np.testing.assert_allclose(before[0], [0.2, 0.2, 0.199, 0.199])
    assert before[2].sum() == 1
    d = np.zeros_like(spread)
    d[1, 0] = -0.4
    d[2, 3] = 0.1
    after = operating_points(spread + d**2, 3, 2)
    positive, negative = near_cut(spread, d, before, after)
    assert positive["count"] == 1 and negative["count"] == 2
    assert negative["beats_cut_lift"] == negative["profile_closer"] == 1
    assert negative["bonus_sum"] == pytest.approx(0.17)
    assert negative["spread_margin_sum"] == pytest.approx(0)


def test_tail_deletions_match_joint_row_column_exclusion_with_refits():
    rng = np.random.default_rng(901)
    scores = rng.normal(size=(30, 30))
    names, masks = exclusions(np.arange(30), np.arange(30)[::-1])
    assert names.count("any_one") == 30
    assert masks[names.index("top5_full_fa"), -5:].all()
    assert masks[names.index("top5_lost"), :5].all()
    expected = []
    for remove in masks:
        keep = scores[~remove][:, ~remove]
        neg = keep[~np.eye(len(keep), dtype=bool)]
        boundary = sorted(neg, reverse=True)[len(neg) // 5]
        expected.append((keep.diagonal() > boundary).sum())
    np.testing.assert_array_equal(deletion_hits(scores, masks, 5), expected)
    with pytest.raises(ValueError, match="Unmatched"):
        deletion_hits(np.ones_like(scores), masks, 5)
    assert concentration([[1, 2], [0, 3]]) == {
        "distinct": 3,
        "events": 6,
        "max": 3,
        "top5": 6,
        "top10": 6,
        "repeated": 5,
    }
