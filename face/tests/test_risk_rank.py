"""Small exhaustive weighted concordance checks on synthetic owners only."""

import numpy as np
import pytest
from numpy.testing import assert_allclose, assert_array_equal

from face.studies import risk_rank


def _direct(scores, y, weights):
    pos = np.flatnonzero(y == 1)
    neg = np.flatnonzero(y == 0)
    left, right = scores[pos][:, None], scores[neg][None, :]
    credit = (left > right) + 0.5 * (left == right)
    pair_weights = weights[:, pos, None] * weights[:, None, neg]
    return (
        np.einsum("rij,ijm->rm", pair_weights, credit)
        / pair_weights.sum((1, 2))[:, None]
    )


@pytest.mark.parametrize("tied", [False, True])
def test_paired_draws_match_every_cross_class_pair(monkeypatch, tied):
    rng = np.random.default_rng(188)
    scores = rng.normal(size=(47, 8))
    if tied:
        scores = scores.round()
    y = np.arange(47) % 3 == 1
    counts = rng.multinomial(47, np.full(47, 1 / 47), 83)
    weights = np.vstack((np.ones(47, dtype=int), counts))
    monkeypatch.setattr(risk_rank, "_BLOCK_CELLS", 47 * 6)
    got = risk_rank.auc_draws(scores, y, weights)
    assert got.shape == (84, 8) and got.dtype == np.float64
    assert_array_equal(got, _direct(scores, y, weights))
    order = rng.permutation(len(y))
    assert_array_equal(
        got, risk_rank.auc_draws(scores[order], y[order], weights[:, order])
    )


def test_grouped_ties_zero_mass_and_fractional_weights():
    y = np.array([1, 0, 0, 1, 0, 1])
    risk = np.array([2.0, 1.0, 2.0, 3.0, 3.0, 3.0])
    scores = np.column_stack((risk, -risk, y, -y, np.ones_like(y)))
    weights = np.array([[1] * 6, [1.5, 0.0, 1.75, 0.25, 0.5, 0.0], [3, 0, 2, 0, 0, 0]])
    got = risk_rank.auc_draws(scores, y, weights)
    assert_allclose(got, _direct(scores, y, weights), rtol=1e-15)
    assert_allclose(got[:, 0] + got[:, 1], 1)
    assert_array_equal(got[:, 2:], [[1.0, 0.0, 0.5]] * 3)
    assert got[-1, 0] == 0.5


def test_one_observed_draw_and_extreme_class_scales():
    y = np.array([1, 0, 1, 0])
    scores = np.array([[3.0], [2.0], [1.0], [0.0]])
    observed = risk_rank.auc_draws(scores, y, np.ones((1, 4)))
    assert_array_equal(observed, [[0.75]])
    weights = np.array([[1] * 4, [1e308] * 4, [1e-300, 1e300] * 2])
    assert_array_equal(risk_rank.auc_draws(scores, y, weights), [[0.75]] * 3)


def test_fractional_owner_weights_keep_perfect_auroc_in_range():
    y = np.arange(119) % 2 == 0
    w = np.random.default_rng(320).random((100, len(y)))
    w[0] = 1
    auc = risk_rank.auc_draws(y[:, None].astype(float), y, w)
    assert (auc <= 1).all()
    assert_allclose(auc, 1, rtol=0, atol=1e-14)


@pytest.mark.parametrize("label", [0, 1])
def test_single_class_is_never_silently_removed_or_imputed(monkeypatch, label):
    scores = np.ones((4, 2))
    with pytest.raises(ValueError, match="both classes"):
        risk_rank.auc_draws(scores, np.full(4, label), np.ones((1, 4)))
    monkeypatch.setattr(risk_rank, "_BLOCK_CELLS", 8)
    y = np.array([0, 1, 1, 0])
    weights = np.ones((5, 4))
    weights[3, y == label] = 0
    with pytest.raises(ValueError, match="Draw 3"):
        risk_rank.auc_draws(scores, y, weights)


@pytest.mark.parametrize("bad", [np.nan, np.inf, -1.0])
def test_invalid_weights_scores_and_labels(bad):
    x, y, w = np.ones((3, 2)), np.array([1.0, 0.0, 1.0]), np.ones((2, 3))
    w[1, 1] = bad
    with pytest.raises(ValueError):
        risk_rank.auc_draws(x, y, w)
    y[2] = bad
    with pytest.raises(ValueError):
        risk_rank.auc_draws(x, y, w[:1])
    x[0, 0] = np.inf
    with pytest.raises(ValueError):
        risk_rank.auc_draws(x, [1, 0, 1], w[:1])


def test_dimensions_and_unit_point_weights():
    x, y, w = np.ones((3, 2)), np.array([1.0, 0.0, 1.0]), np.ones((2, 3))
    for scores, labels, weights in (
        (x[:, 0], y, w),
        (x[:, :0], y, w),
        (x, y[:, None], w),
        (x, y[:-1], w),
        (x, y, w[0]),
        (x, y, w[:0]),
        (x, y, w[:, :2]),
        (x, y, 2 * w),
        (x.astype(complex), y, w),
    ):
        with pytest.raises(ValueError):
            risk_rank.auc_draws(scores, labels, weights)
