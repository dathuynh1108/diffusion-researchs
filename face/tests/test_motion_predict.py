"""Synthetic checks for signed gallery construction and held-view evaluation."""

import numpy as np
import pytest

from face.studies import motion_predict as mp
from face.studies.pose_templates import unit


def test_donors_cover_every_distinct_pair_once():
    for n in (15, 200):
        draws = np.stack(list(mp.donors(n)))
        indices = np.arange(n)
        assert draws.shape == (n - 1, n)
        assert (draws != indices).all()
        assert (np.sort(draws, axis=1) == indices).all()
        assert (np.sort(np.vstack([draws, indices]), axis=0) == indices[:, None]).all()


def test_interpolation_and_tangent_norm_and_leave_out():
    left, right = unit(np.random.default_rng(751).normal(size=(2, 8, 10)))
    c, d = (left + right) / 2, (right - left) / 2
    for p in (-1, -0.75, 0.5, 1):
        templates = mp.predictions(left, right, p)
        expected = unit((1 - p) * left + (1 + p) * right)
        np.testing.assert_allclose(templates["own"], expected)
        if abs(p) == 1:
            np.testing.assert_array_equal(templates["own"], templates["endpoint"])
        for i in range(len(left)):
            shared = np.delete(d, i, axis=0).mean(0)
            np.testing.assert_allclose(templates["shared"][i], unit(c[i] + p * shared))
    matched = mp.matched_motion(c, d, np.roll(d, 1, axis=0))
    np.testing.assert_allclose((matched * c).sum(1), 0, atol=1e-14)
    np.testing.assert_allclose(np.linalg.norm(matched, axis=1), np.linalg.norm(d, axis=1))
    with pytest.raises(ValueError, match="clipped"):
        mp.predictions(left, right, 2)


def test_enrollment_and_probes_never_overlap():
    pointing = np.arange(15 * 2 * 13).reshape(15, 2, 13, 1)
    cases = list(mp.cases(pointing, "Pointing"))
    assert len(cases) == 16
    for angle, direction, pan, pos, q, l, r in cases:
        enrollment = int(direction == "B_to_A")
        assert int(angle) == abs(pan) and int(angle) in (30, 45, 75, 90)
        assert pos == np.sign(pan) * min(1, abs(pan) / 60)
        np.testing.assert_array_equal(q, pointing[:, 1 - enrollment, pan // 15 + 6])
        np.testing.assert_array_equal(l, pointing[:, enrollment, 2])
        np.testing.assert_array_equal(r, pointing[:, enrollment, 10])
    fei = np.arange(200 * 10).reshape(200, 10, 1)
    ratios = {1: -1, 3: -5 / 7, 8: 5 / 7, 10: 1}
    for _, _, view, pos, q, l, r in mp.cases(fei, "FEI"):
        assert ratios.pop(view) == pytest.approx(pos)
        np.testing.assert_array_equal(q, fei[:, view - 1])
        np.testing.assert_array_equal(l, fei[:, 1])
        np.testing.assert_array_equal(r, fei[:, 8])
    assert not ratios


def test_paired_summary_counts_people_and_averages_ranks_after_scoring():
    z = unit(np.random.default_rng(105).normal(size=(6, 10, 23)))
    summary, paired, _ = mp.analyze(z, "FEI", "fake")
    assert all(r["people"] == 6 and r["decisions"] == 12 for r in summary)
    for row in paired:
        assert sum(row["people_" + k] for k in ("better", "worse", "tied")) == 6
        if row["control"] == "wrong":
            delta = row["own_minus_control"]
            assert row["donor_min_delta"] - 1e-12 <= delta <= row["donor_max_delta"] + 1e-12
        if row["condition"] == "1_10" and row["control"] == "endpoint":
            assert row["people_tied"] == 6 and row["lo"] == row["hi"] == 0
    _, _, _, p, q, l, r = next(mp.cases(z, "FEI"))
    stats, wrong = mp.evaluate(q, l, r, p)
    np.testing.assert_allclose(stats["wrong"], wrong.mean(axis=0))
    # A query permutation changes the scored rows but never the gallery.
    reversed_stats, _ = mp.evaluate(q[::-1], l, r, p)
    for method, data in stats.items():
        np.testing.assert_allclose(
            (data[:, 1] + 5 * data[:, 2])[::-1],
            reversed_stats[method][:, 1] + 5 * reversed_stats[method][:, 2],
        )
