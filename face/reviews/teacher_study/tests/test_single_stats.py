"""Check matched log-ROC against explicit bootstrap copies and step integration."""

from itertools import pairwise

import numpy as np
import pytest
from numpy.testing import assert_allclose, assert_array_equal

from face.reviews.teacher_study.analysis.single_stats import summarize


def _direct(s, owners):
    positives = s[:, owners, owners].ravel()
    i, j = np.nonzero(owners[:, None] != owners[None, :])
    negative = np.sort(s[:, owners[i], owners[j]].ravel())[::-1]
    n = len(negative)

    def tar(budget):
        return (positives > negative[budget]).mean()

    # Integrate constant TAR between consecutive integer changes of the FA budget.
    interior = np.arange(n // 10000 + 1, n // 1000 + 1) / n
    grid = np.unique(np.r_[1e-4, interior, 1e-3])
    area = sum(
        tar(int(n * (left + right) / 2)) * np.log10(right / left)
        for left, right in pairwise(grid)
    )
    return area, tar(n // 1000), tar(n // 10000)


@pytest.mark.parametrize("case", ["continuous", "ties", "concentrated"])
def test_all_draws_against_direct_integration(case):
    rng = np.random.default_rng(529)
    n = 23
    s = rng.normal(size=(31, n, n))
    diagonal = np.arange(n)
    s[:, diagonal, diagonal] += 3.3
    if case == "ties":
        s = s.round(1)
    if case == "concentrated":
        # More high scores on one pair than the initial retained tail. Many
        # draws lose the entire pair and must search deeper for the cutoff.
        n = 9
        s = rng.normal(size=(100, n, n))
        s[:, np.arange(n), np.arange(n)] += 3.1
        s[:, 0, 1] = 20
    seed, reps = 915, 49
    w = np.random.default_rng(seed).multinomial(n, np.ones(n) / n, size=reps)
    owners = [np.arange(n), *(np.arange(n).repeat(row) for row in w)]
    expected = np.array([_direct(s, ids) for ids in owners])
    observed = summarize(s, reps=reps, seed=seed)
    keys = ("log_tar", "tar_1000", "tar_10000")
    assert set(observed) == set(keys)
    for col, key in enumerate(keys):
        assert observed[key].shape == (reps + 1,)
        assert_allclose(observed[key], expected[:, col], rtol=0, atol=1e-14)
        assert_array_equal(observed[key][:1], summarize(s)[key])


def test_exact_budget_boundaries_and_repeated_negatives():
    # N=10,000. Negative ranks >= each positive are 0, 1, 9, 10 and 11.
    s = np.zeros((500, 5, 5))
    s[:, np.arange(5), np.arange(5)] = [1, 0.9, 0.8, 0.7, 0.6]
    s[:11, 0, 1] = [0.9, *([0.8] * 8), 0.7, 0.6]
    result = summarize(s)
    assert_allclose(result["tar_10000"], [0.4])
    assert_allclose(result["tar_1000"], [0.8])
    assert_allclose(result["log_tar"], [(2 + np.log10(10 / 9)) / 5])


def test_small_panels_reject_ties_and_redraw_degenerate_samples():
    s = np.ones((2, 2, 2))
    for expected in (0, 1):
        result = summarize(s, reps=100)
        for values in result.values():
            assert_array_equal(values, np.full(101, expected))
        s[:, np.arange(2), np.arange(2)] = 2


@pytest.mark.parametrize("shape", [(4, 4), (0, 3, 3), (1, 1, 1), (4, 3, 4)])
def test_invalid_shape(shape):
    with pytest.raises(ValueError):
        summarize(np.zeros(shape))


def test_invalid_scores_or_draws():
    with pytest.raises(ValueError):
        summarize(np.full((2, 3, 3), np.nan))
    for reps in (-1, 0.5):
        with pytest.raises(ValueError):
            summarize(np.zeros((2, 3, 3)), reps=reps)
