"""Check the risk model against independent synthetic optimality conditions."""

import numpy as np
import pytest
from numpy.testing import assert_allclose, assert_array_equal

from face.studies.risk_model import predict


def _sample():
    rng = np.random.default_rng(752)
    features = rng.normal(size=(161, 9)) * np.arange(1, 10) + 3
    features[:, 8] -= 7 * features[:, 0] + 2 * features[:, 5]
    y = rng.random(120) < 0.3
    return features[:120], y, features[120:]


def _design(cal, x, count):
    z = (x - cal.mean(0)) / cal.std(0)
    return np.column_stack((np.ones(len(x)), z[:, :count]))


def test_logistic_probabilities_satisfy_summed_likelihood_score():
    cal, y, test = _sample()
    got = predict(cal, y, np.vstack((cal, test)))
    assert set(got) == {
        "geometry",
        "base",
        "full",
        "residual",
        "raw_high",
        "residual_high",
    }
    for name, count in (("geometry", 4), ("base", 8), ("full", 9)):
        x = _design(cal, cal, count)
        p = got[name][: len(cal)]
        # Recover the slopes independently from the calibration predictions.
        beta = np.linalg.lstsq(x, np.log(p / (1 - p)), rcond=None)[0]
        gradient = x.T @ (p - y) + np.r_[0, beta[1:]]
        assert_allclose(gradient, 0, atol=1e-9)
        expected = 1 / (1 + np.exp(-(_design(cal, test, count) @ beta)))
        assert_allclose(got[name][len(cal) :], expected, atol=1e-13, rtol=0)


def test_ridge_matches_augmented_least_squares_on_raw_target():
    cal, y, test = _sample()
    x = _design(cal, cal, 8)
    beta = np.linalg.lstsq(
        np.vstack((x, np.eye(9)[1:])), np.r_[cal[:, 8], np.zeros(8)], rcond=None
    )[0]
    train_residual = cal[:, 8] - x @ beta
    residual = test[:, 8] - _design(cal, test, 8) @ beta
    for labels in (y, ~y):
        got = predict(cal, labels, test)
        assert_allclose(got["residual"], residual, atol=1e-12, rtol=0)
        assert_array_equal(got["raw_high"], test[:, 8] > np.quantile(cal[:, 8], 0.8))
        assert_array_equal(
            got["residual_high"], residual > np.quantile(train_residual, 0.8)
        )


def test_constant_predictors_and_strict_ties():
    cal = np.full((10, 9), 0.1)
    test = np.full((3, 9), 1e4)
    test[:, 8] = [0.1, 0.11, 0.09]
    got = predict(cal, np.arange(10) < 3, test)
    for name in ("geometry", "base", "full"):
        assert_allclose(got[name], [0.3] * 3)
    assert_allclose(got["residual"], [0, 0.01, -0.01])
    for name in ("raw_high", "residual_high"):
        assert got[name].dtype == np.bool_
        assert_array_equal(got[name], [False, True, False])


def test_heldout_composition_cannot_affect_predictions_or_cutoffs():
    cal, y, test = _sample()
    before = predict(cal, y, test)
    after = predict(cal, y, np.vstack((test, 1e5 * test)))
    for name, values in before.items():
        assert values.shape == (len(test),)
        assert_allclose(values, after[name][: len(test)], rtol=0, atol=1e-12)


def test_separation_and_collinearity_are_regularized_on_sum_scale():
    y = np.arange(40) < 20
    cal = np.tile(np.where(y, 1, -1)[:, None], (1, 9))
    got = predict(cal, y, cal[:1])
    twice = predict(np.tile(cal, (2, 1)), np.tile(y, 2), cal[:1])
    for name in ("geometry", "base", "full"):
        assert 0.5 < got[name][0] < twice[name][0] < 1


def test_invalid_design_labels_and_nonfinite_rows():
    cal, y, test = _sample()
    for train, labels, target in (
        (cal[:, :8], y, test),
        (cal, y, test[0]),
        (cal, y[:, None], test),
        (cal, y[:-1], test),
        (cal, np.zeros_like(y), test),
        (cal, np.ones_like(y), test),
        (cal, y * 2, test),
        (cal, y * np.nan, test),
        (cal.astype(complex), y, test),
        (cal * np.nan, y, test),
        (cal, y, np.full_like(test, np.inf)),
    ):
        with pytest.raises(ValueError):
            predict(train, labels, target)
