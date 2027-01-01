"""Synthetic checks for CFP slot order, calibration separation and paired effects."""

from itertools import product

import numpy as np
import pytest
from numpy.testing import assert_allclose, assert_array_equal

from face.reviews.teacher_study.analysis.compact_eval import contrasts, evaluate, scores
from face.reviews.teacher_study.analysis.single_stats import summarize


def test_scores_preserve_each_profile_frontal_pair_and_owner_direction():
    z = np.random.default_rng(800).normal(size=(5, 14, 7))
    z /= np.linalg.norm(z, axis=-1, keepdims=True)
    result = scores(z)
    assert result.shape == (40, 5, 5)
    for slot, (p, f) in enumerate(product(range(10, 14), range(10))):
        expected = [[a[p] @ b[f] for b in z] for a in z]
        assert_allclose(result[slot], expected, atol=1e-14)


def _threshold(panel, denom):
    neg = np.sort(panel[:, ~np.eye(panel.shape[1], dtype=bool)].ravel())[::-1]
    return neg[len(neg) // denom]


def _counts(test, limit):
    same = np.eye(test.shape[1], dtype=bool)
    return (test[:, same] > limit).sum(), (test[:, ~same] > limit).sum()


@pytest.mark.parametrize("ties", [False, True])
def test_matched_and_fixed_counts_on_different_sized_panels(ties):
    rng = np.random.default_rng(1432)
    cal = rng.normal(loc=-0.7, size=(40, 19, 19))
    test = rng.normal(size=(40, 21, 21))
    test[:, np.arange(21), np.arange(21)] += 3.2
    if ties:
        test, cal = test.round(0), cal.round(0)
    stats, samples = evaluate(cal, test, reps=31)
    expected = summarize(test, reps=31)
    assert samples.keys() == expected.keys()
    for k in expected:
        assert_array_equal(samples[k], expected[k])
    assert stats["log_tar"] == samples["log_tar"][0]
    assert stats["genuine"] == 40 * 21
    assert stats["impostors"] == 40 * 21 * 20
    assert len(stats) == 15
    for d in (1000, 10000):
        fixed = _threshold(cal, d)
        tp, fa = _counts(test, _threshold(test, d))
        assert stats[f"threshold_{d}"] == fixed
        assert (stats[f"fixed_tp_{d}"], stats[f"fixed_fa_{d}"]) == _counts(test, fixed)
        assert (stats[f"tp_{d}"], stats[f"fa_{d}"]) == (tp, fa)
        assert stats[f"tar_{d}"] == samples[f"tar_{d}"][0] == tp / (40 * 21)


def test_changing_calibration_only_changes_fixed_decisions_and_cuts():
    test = np.zeros((40, 8, 8))
    first, _ = evaluate(test - 1, test, reps=0)
    second, _ = evaluate(test, test, reps=0)
    for d in (1000, 10000):
        assert first[f"tp_{d}"] == second[f"tp_{d}"] == 0
        assert first[f"fa_{d}"] == second[f"fa_{d}"] == 0
        assert first[f"fixed_tp_{d}"] == 320 and first[f"fixed_fa_{d}"] == 2240
        assert second[f"fixed_tp_{d}"] == second[f"fixed_fa_{d}"] == 0


@pytest.mark.parametrize("interaction", [False, True])
def test_contrasts_use_paired_draws_excluding_point(interaction):
    keys = ("log_tar", "tar_1000", "tar_10000")
    rng = np.random.default_rng(854)
    methods = {name: {k: rng.random(17) for k in keys} for name in "abcd"}
    lhs, rhs = (("a", "d"), ("b", "c")) if interaction else (("a",), ("b",))
    result = contrasts(methods, lhs, rhs)
    assert len(result) == 9
    for k in keys:
        change = methods["a"][k] - methods["b"][k]
        if interaction:
            change -= methods["c"][k] - methods["d"][k]
        assert_allclose(result[k + "_delta"], change[0])
        assert_allclose(
            [result[k + "_low"], result[k + "_high"]],
            np.percentile(change[1:], [2.5, 97.5]),
        )


def test_invalid_shapes_and_missing_draws():
    with pytest.raises(ValueError):
        scores(np.ones((3, 14, 2)))
    with pytest.raises(ValueError):
        scores(np.ones((3, 13, 1)))
    s = np.zeros((40, 3, 3))
    with pytest.raises(ValueError):
        evaluate(s[:39], s, reps=0)
    _, point = evaluate(s, s, reps=0)
    with pytest.raises(ValueError):
        contrasts({"a": point}, ("a",), ("a",))
