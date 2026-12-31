"""Synthetic checks for the day-disjoint axis transfer and paired inference."""

import numpy as np
import pytest

from face.studies import axis_days as study


def test_pose_extent_excludes_other_endpoint_from_same_day_and_all_late_days():
    blocks = [([0, 1, 2], [3, 4]), ([5, 6], [7])]
    yaw = np.array([1, 80, 12, -30, 5, 16, 0, 89, 0, -85, 18, 7, 4, 30, 0, 95])
    pairs, probes, labels = study.roster(blocks, yaw)
    np.testing.assert_array_equal(pairs, [[0, 3], [12, 10]])
    np.testing.assert_array_equal(labels, [0, 0, 0, 0, 1, 1])
    np.testing.assert_array_equal(probes, [6, 7, 8, 9, 14, 15])
    rng = np.random.default_rng(80)
    for _ in range(50):
        ids = study.roster(blocks, yaw, rng)[0]
        assert np.all(ids[:, 0] // 2 != ids[:, 1] // 2)
        assert not np.intersect1d(ids // 2, probes // 2).size
    with pytest.raises(ValueError, match="Day reused"):
        study.roster([([0, 1], [1])], yaw)
    with pytest.raises(ValueError, match="Bad day"):
        study.roster([([0, 2], [1])], yaw)


def test_fixed_template_order_invariant_to_offset_and_photo_swap():
    rng = np.random.default_rng(511)
    z = study.unit(rng.normal(size=(12, 8)))
    pairs = np.arange(6).reshape(3, 2)
    probes = np.arange(6, 12)
    truth = np.repeat(np.arange(3), 2)
    original = study.scores(z, (pairs, probes, truth))
    swapped = study.scores(z, (pairs[:, ::-1], probes, truth))
    for key in study.METHODS:
        np.testing.assert_allclose(original[key], swapped[key])
    for a, b in (("mean", "mean_c"), ("mean_axis", "full")):
        np.testing.assert_array_equal(original[a].argsort(0), original[b].argsort(0))
        assert study.per_template_auc(original[a], truth) == study.per_template_auc(
            original[b], truth
        )


def test_strict_rejection_at_budget_boundary_even_when_impostors_tie():
    scores = np.array([[0.6, 0.8], [0.7, 0.6], [0.6, 0.6], [0.1, 0.5]])
    labels = np.array([0, 0, 1, 1])
    values, accepted, subject = study.observations(scores, labels, denominator=2)
    assert values["fa"] == 1
    np.testing.assert_array_equal(accepted, [False, True, False, False])
    np.testing.assert_allclose(subject[:, 1], [0.5, 0.75])


def test_weighted_threshold_matches_expansion_with_duplicate_people_and_unequal_probes():
    labels = np.array([0, 0, 0, 1, 1, 2])
    scores = np.random.default_rng(456).random((6, 3))
    weights = np.array([[1, 1, 1], [2, 0, 1], [1, 2, 0]])
    expected = []
    for w in weights:
        neg, pos = [], []
        for row, i in zip(scores, labels, strict=True):
            pos.extend([row[i]] * w[i])
            for j in range(3):
                if j != i:
                    neg.extend([row[j]] * w[i] * w[j])
        cut = sorted(neg, reverse=True)[len(neg) // 3]
        expected.append(np.mean(np.array(pos) > cut))
    actual = study.resample_tar(scores, labels, weights, denominator=3)
    np.testing.assert_allclose(actual, expected)


def test_zero_difference_has_zero_paired_uncertainty():
    rng = np.random.default_rng(72)
    truth = np.repeat(np.arange(3), 2)
    scores = rng.normal(size=(6, 3))
    observed = study.observations(scores, truth)
    sampled = rng.normal(size=(50, 3))
    result = study.differences({"m": observed}, {"m": sampled}, "m", "m")
    for key in ("tar", "rank1", "margin"):
        assert result[key]["bounds"] == [0, 0]
        assert result[key]["people_up"] == result[key]["people_down"] == 0
