"""Regression tests for the fixed CFP axis replay."""

import numpy as np
import pytest

from face.studies.axis_cfp import compare, matrices
from face.studies.pose_templates import unit


def test_axis_equals_an_unordered_template_pair_and_fixed_coefficients():
    rng = np.random.default_rng(322)
    q, a, b = unit(rng.standard_normal((3, 15, 12)))
    scores = matrices(q, a, b)
    reversed_order = matrices(q, b, a)
    assert set(scores) == {"mean", "mean_axis", "mean_c", "full", "best", "arc"}
    for key, value in scores.items():
        np.testing.assert_allclose(reversed_order[key], value, atol=1e-12)
    # Calculate directly from endpoint cosines, without normalizing a vector sum.
    c = (a * b).sum(1)
    left, right = q @ a.T, q @ b.T
    mean = (left + right) / np.sqrt(2 + 2 * c)
    axis_squared = (left - right) ** 2 / (2 - 2 * c)
    np.testing.assert_allclose(scores["mean"], mean)
    np.testing.assert_allclose(scores["mean_axis"], mean + axis_squared)
    np.testing.assert_allclose(scores["mean_c"], mean - 0.1 * c)
    np.testing.assert_allclose(scores["full"], mean + axis_squared - 0.1 * c)
    np.testing.assert_allclose(scores["best"], np.maximum(left, right))
    assert np.all(scores["arc"] >= scores["best"] - 1e-12)
    with pytest.raises(ValueError, match="Degenerate"):
        matrices(q, a, a)


def test_paired_flips_use_both_reference_decisions():
    scores = np.random.default_rng(902).uniform(-0.5, 0.5, size=(20, 20))
    method = {k: scores.copy() for k in ("mean", "mean_c", "full")}
    np.fill_diagonal(method["mean"], -1)
    np.fill_diagonal(method["mean_c"], 1)
    np.fill_diagonal(method["full"], np.tile([1, -1], 10))
    rows = {r["method"]: r for r in compare(method, 8, 10)}
    full, adjusted = rows["full"], rows["full_vs_mean_c"]
    for kind in ("roc", "cross"):
        assert full[kind + "_ta"] == adjusted[kind + "_ta"] == 10
        assert full[kind + "_fixed"] == adjusted[kind + "_lost"] == 10
        assert adjusted[kind + "_fixed"] == full[kind + "_lost"] == 0
    assert {r["roc_fa"] for r in rows.values()} == {38}
