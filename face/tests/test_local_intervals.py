"""Use explicit duplicated rosters to check both low-FAR bootstrap policies."""

import numpy as np
import pytest

from face.studies.local_intervals import compare


def _expanded(cal, test, *, far, repeats, seed):
    rng = np.random.default_rng(seed)

    def roster(n):
        while True:
            ids = rng.integers(n, size=n)
            if len(set(ids)) > 1:
                return ids

    def negatives(score, ids):
        pairs = score[np.ix_(ids, ids)]
        return pairs[ids[:, None] != ids]

    def boundary(values):
        return np.sort(values)[::-1][int(far * len(values))]

    changes = []
    for _ in range(repeats):
        c, t = roster(len(cal[0])), roster(len(test[0]))
        rates = []
        for fit, evaluate in zip(cal, test, strict=True):
            fixed = boundary(negatives(fit, c))
            impostors = negatives(evaluate, t)
            genuine = evaluate[t, t]
            rates.append(
                np.array(
                    [
                        np.mean(genuine > boundary(impostors)),
                        np.mean(genuine > fixed),
                        np.mean(impostors > fixed),
                    ]
                )
            )
        changes.append(rates[1] - rates[0])
    low, high = np.percentile(changes, [2.5, 97.5], axis=0)
    return {
        "roc_low": low[0],
        "roc_high": high[0],
        "tar_low": low[1],
        "tar_high": high[1],
        "far_low": low[2],
        "far_high": high[2],
    }


@pytest.mark.parametrize("far", [0, 1e-4, 0.05, 0.4])
def test_asymmetric_scores_match_explicit_resampling(far):
    rng = np.random.default_rng(18)
    cal = rng.integers(-20, 20, size=(2, 14, 14)).astype(float)
    test = rng.integers(-20, 30, size=(2, 23, 23)).astype(float)
    kwargs = {"repeats": 101, "seed": 317, "far": far}
    expected = _expanded(cal, test, **kwargs)
    assert compare(*cal, *test, **kwargs) == pytest.approx(expected)


def test_high_scores_concentrated_on_one_missing_identity_and_shifted_test():
    rng = np.random.default_rng(991)
    cal = rng.normal(size=(2, 37, 37))
    # More than one block. Many accepted impostors under calibration, but
    # ROC must search past the initial tail when identity 0 is not sampled.
    test = rng.normal(loc=3, size=(2, 137, 137))
    test[:, 0, :] = 30
    test[:, :, 0] = 30
    np.fill_diagonal(test[0], 6)
    np.fill_diagonal(test[1], 8)
    kwargs = {"repeats": 40, "seed": 8, "far": 1e-4}
    expected = _expanded(cal, test, **kwargs)
    assert compare(*cal, *test, **kwargs) == pytest.approx(expected)


def test_strict_ties_and_distinct_calibration_and_test_boundaries():
    # Every valid two-person draw includes both identities. At zero budget,
    # test cutoffs are 0.3 and 0.7 while calibration gives 0.5 for both.
    cal = np.array([[1.0, 0.5], [0.25, 1.0]])
    base = np.array([[0.5, 0.3], [0.1, 0.5]])
    alt = np.array([[0.7, 0.7], [0.5, 0.6]])
    assert compare(cal, cal, base, alt, repeats=20) == {
        "roc_low": -1.0,
        "roc_high": -1.0,
        "tar_low": 1.0,
        "tar_high": 1.0,
        "far_low": 0.5,
        "far_high": 0.5,
    }


def test_paired_draws_cancel_for_identical_scores_and_rescaled_units():
    rng = np.random.default_rng(289)
    cal = rng.normal(size=(20, 20)).T
    test = rng.normal(size=(35, 35)).T
    cal.flags.writeable = test.flags.writeable = False
    for scale in (1, 2):
        result = compare(cal, scale * cal, test, scale * test, repeats=40, far=0.01)
        assert set(result.values()) == {0.0}


@pytest.mark.parametrize("kwargs", [{"far": -0.1}, {"far": 1}, {"repeats": 0}])
def test_undefined_budget_or_draw_count(kwargs):
    with pytest.raises(ValueError):
        compare(*([np.eye(2)] * 4), **kwargs)


def test_pair_shapes_and_finiteness():
    scores = np.eye(5)
    for invalid in (np.eye(4), np.ones((5, 6)), np.full((5, 5), np.nan)):
        with pytest.raises(ValueError):
            compare(scores, scores, scores, invalid)
