"""Negative controls for the direction subtraction experiment."""

import numpy as np
import pytest

from face.studies.motion_null import (
    assignments,
    audit,
    metrics,
    rank,
    summary,
    tangent_noise,
)
from face.studies.motion_templates import templates, unit


def test_all_donor_slots_are_distinct_and_each_is_a_derangement():
    ids = np.arange(17)
    donors = assignments(len(ids), np.random.default_rng(5))
    for slot in donors:
        np.testing.assert_array_equal(np.sort(slot), ids)
    assert all(len(set(row)) == 4 for row in np.vstack((ids, donors)).T)


def test_random_tangents_have_unit_norm_and_no_component_along_own_center():
    rng = np.random.default_rng(8)
    center = unit(rng.normal(size=(24, 2, 13)))
    direction = tangent_noise(center, rng)
    np.testing.assert_allclose((direction * center).sum(2), 0, atol=1e-14)
    np.testing.assert_allclose(np.linalg.norm(direction, axis=2), 1)


def test_static_prediction_can_raise_residual_rank_despite_worse_error():
    # Every observed direction is identical. Only the subtracted vectors differ.
    d = np.zeros((7, 2, 8))
    d[:, :, -1] = 1
    p = np.repeat(np.eye(7, 8)[:, None], 2, axis=1)
    baseline = metrics(d, np.zeros_like(d))
    assert baseline["prediction_mse"] == 1
    assert baseline["prediction_cosine"] is None
    assert baseline["residual_rank"] == pytest.approx(1 / 7)
    after = metrics(d, p)
    assert after["prediction_cosine"] == 0
    assert after["prediction_mse"] == 2
    assert after["residual_rank"] == 1
    assert rank(np.eye(2)) == 1


def test_paired_draws_are_reproducible_and_use_raw_prediction_error():
    rng = np.random.default_rng(91)

    def sample(n):
        x = rng.normal(size=(n, 2, 8, 12))
        g = rng.normal(size=(n, 2, 8, 2))
        idx = np.broadcast_to([0, 7], (n, 2, 2))
        return templates(x, g, idx, np.ones(n, dtype=bool))

    fit, test = sample(14), sample(9)
    rows = list(audit(fit, test, draws=2))
    assert rows == list(audit(fit, test, draws=2))
    result = list(summary([dict(r, model="toy", n_fit=14, n_test=9) for r in rows]))
    assert len(result) == 11
    for r in result:
        expected = 1 + r["prediction_energy"] - 2 * r["prediction_dot"]
        assert r["prediction_mse"] == pytest.approx(expected)
        assert r["draws"] == (
            1 if r["test"] == "observed" and "shuffled" not in r["predictor"] else 2
        )
