"""One-pass MUCT resplit checks without reading any benchmark data."""

import numpy as np
import pytest

from face.studies import camera_scores, pose_resplit
from face.studies.quality_alignment import _unit


def test_ten_deterministic_balanced_repartitions_of_development_only():
    dev, check = camera_scores.split(np.arange(276))
    plan = list(pose_resplit.splits())
    assert len(plan) == 10
    assert len({tuple(sorted(fit)) for fit, _ in plan}) == 10
    rng = np.random.default_rng(7904)
    for fit, val in plan:
        assert len(fit) == len(val) == 69
        np.testing.assert_array_equal(np.r_[fit, val], rng.permutation(dev))
        assert set(fit).isdisjoint(val)
        assert set(fit) | set(val) == set(dev)
        assert set(check).isdisjoint(np.r_[fit, val])


def test_equal_budget_rates_match_explicit_cross_light_pairs():
    rng = np.random.default_rng(19)
    z = _unit(rng.normal(size=(19, 1, 1, 13)) + rng.normal(size=(19, 2, 5, 13)))
    dots = np.einsum("iad,jbd->ijab", z[:, 0], z[:, 1])
    mask = np.eye(len(z), dtype=bool)
    true = dots[mask].ravel()
    impostors = dots[~mask].ravel()
    ranks = np.array([(impostors >= p).sum() for p in true])
    expected = [
        -np.log10(np.clip(1000 * ranks / len(impostors), 0.1, 1)).mean(),
        (ranks <= len(impostors) // 1000).mean(),
    ]
    np.testing.assert_allclose(pose_resplit.rates(z), expected, atol=1e-14)


def test_measuring_ignores_check_and_flipped_validation_images():
    rng = np.random.default_rng(63)
    fit, val = next(pose_resplit.splits())
    raw, flip = _unit(rng.normal(size=(2, 276, 2, 5, 9)))
    expected = pose_resplit.measure(raw, flip, fit, val)
    assert set(expected) == {"wccn", "augmented", "permuted"}
    _, check = camera_scores.split(np.arange(len(raw)))
    raw[check] = np.nan
    flip[np.r_[val, check]] = np.nan
    observed = pose_resplit.measure(raw, flip, fit, val)
    for name in expected:
        np.testing.assert_array_equal(observed[name], expected[name])


def test_win_counts_use_paired_means_over_seeds_for_each_split():
    def seed(delta):
        return {
            "wccn": (0.7, 0.8),
            "augmented": (0.7 + delta, 0.8 - delta),
            "permuted": (0.6, 0.7),
        }

    points = [
        [seed(0.08), seed(-0.01), seed(-0.01), seed(-0.02)],
        [seed(-0.08), seed(0.02), seed(0.01), seed(0.01)],
        [seed(0)] * 4,
    ]
    rows = list(pose_resplit.summarize(points))
    assert len(rows) == 4
    for row in rows:
        if row["control"] == "wccn":
            assert (row["wins"], row["ties"]) == (1, 1)
            assert row["delta_mean"] == pytest.approx(0)
            assert row["delta_min"] == pytest.approx(-0.01)
            assert row["delta_max"] == pytest.approx(0.01)
        else:
            assert row["wins"] == 3
            assert row["delta_mean"] == pytest.approx(0.1)
