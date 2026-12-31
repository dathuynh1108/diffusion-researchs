"""Check weighted identity resampling against explicitly duplicated rosters."""

import numpy as np
import pytest

from face.studies.motion_bootstrap import intervals


def _expanded(cal, test, repeats, seed, far):
    """Small reference implementation with no weights or cached score tails."""
    rng = np.random.default_rng(seed)

    def roster(n):
        while True:
            ids = rng.integers(n, size=n)
            if np.unique(ids).size > 1:
                return ids

    def impostors(scores, ids):
        expanded = scores[np.ix_(ids, ids)]
        return expanded[ids[:, None] != ids]

    changes = []
    for _ in range(repeats):
        c, t = roster(len(cal[0])), roster(len(test[0]))
        rates = []
        for fit, evaluate in zip(cal, test, strict=True):
            negatives = np.sort(impostors(fit, c))[::-1]
            cutoff = negatives[int(far * len(negatives))]
            tar = np.mean(evaluate[t, t] > cutoff)
            fpr = np.mean(impostors(evaluate, t) > cutoff)
            rates.append(np.array([tar, fpr]))
        changes.append(rates[1] - rates[0])
    low, high = np.percentile(changes, [2.5, 97.5], axis=0)
    return {"tar_low": low[0], "tar_high": high[0], "far_low": low[1], "far_high": high[1]}


@pytest.mark.parametrize("far", [0, 0.001, 0.25])
def test_matches_expanded_asymmetric_rosters_with_ties_and_tail_fallback(far):
    rng = np.random.default_rng(9801)
    cal = rng.integers(-20, 21, size=(2, 13, 13)).astype(float)
    test = rng.integers(-15, 27, size=(2, 9, 9)).astype(float)
    kwargs = {"repeats": 101, "seed": 172, "far": far}
    expected = _expanded(cal, test, **kwargs)
    actual = intervals(*cal, *test, **kwargs)
    assert actual == pytest.approx(expected)


def test_boundary_ties_are_rejected_even_for_genuine_pairs_and_zero_budget():
    # Two identities force both off-diagonal directions to appear once in
    # every valid draw. Alternate wins both genuine pairs and one impostor.
    cal = np.array([[1, 0.25], [0.5, 1]])
    base = np.full((2, 2), 0.5)
    alt = np.array([[0.6, 0.5], [0.7, 0.6]])
    assert intervals(cal, cal, base, alt, repeats=15) == {
        "tar_low": 1.0,
        "tar_high": 1.0,
        "far_low": 0.5,
        "far_high": 0.5,
    }


def test_identical_methods_cancel_exactly_and_leave_scores_untouched():
    rng = np.random.default_rng(388)
    cal, test = rng.normal(size=(20, 20)), rng.normal(size=(30, 30))
    cal.flags.writeable = test.flags.writeable = False
    assert intervals(cal, cal, test, test, repeats=50) == {
        "tar_low": 0.0,
        "tar_high": 0.0,
        "far_low": 0.0,
        "far_high": 0.0,
    }


def test_recalibrates_each_method_with_shared_draws():
    rng = np.random.default_rng(21)
    cal = rng.normal(size=(25, 25))
    test = rng.normal(size=(18, 18))
    # The alternate method changes units. Reusing the baseline threshold or
    # resampling either split independently across methods would change rates.
    actual = intervals(cal, 3 * cal + 7, test, 3 * test + 7, repeats=80, far=0.05)
    assert all(limit == 0 for limit in actual.values())


@pytest.mark.parametrize("bad", [np.eye(1), np.eye(3), np.ones((2, 3)), np.full((2, 2), np.nan)])
def test_rejects_invalid_or_unpaired_scores(bad):
    score = np.eye(2)
    with pytest.raises(ValueError):
        intervals(score, score, score, bad)


@pytest.mark.parametrize("kwargs", [{"repeats": 0}, {"far": -0.1}, {"far": 1}])
def test_rejects_undefined_calibration(kwargs):
    with pytest.raises(ValueError):
        intervals(*([np.eye(2)] * 4), **kwargs)
