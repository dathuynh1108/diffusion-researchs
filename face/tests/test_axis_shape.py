"""Synthetic controls for the two fixed projection changes and the matched ROC."""

import numpy as np
import pytest

from face.studies.axis_shape import METHODS, evaluate, scores
from face.studies.pose_templates import unit


def test_unit_plane_peak_and_near_coincident_limit():
    angle = np.deg2rad([0, 30, 60, 90])
    m, d2 = np.cos(angle), np.sin(angle) ** 2
    c = 1 - 1e-8
    values = dict(scores(m, d2, c))
    assert values["full"].argmax() == 2
    assert values["full"][2] - values["full"][0] == pytest.approx(0.25)
    assert np.all(np.diff(values["half"]) < 0)
    np.testing.assert_allclose(values["variance"], values["spread"], rtol=0, atol=5.1e-9)


def test_pooled_roc_against_dense_endpoint_formulas():
    rng = np.random.default_rng(973)
    n = 73
    a, b = unit(rng.normal(size=(2, n, 32)))
    q = unit(rng.normal(size=(8, n, 32)) + 1.5 * a)
    left, right = q @ a.T, q @ b.T
    c = (a * b).sum(1)
    m = (left + right) / np.sqrt(2 + 2 * c)
    s = m - 0.1 * c
    v = (left - right) ** 2 / 4
    dense = [m, s, s + 2 * v / (1 - c), s + v / (1 - c), s + v]
    actual = evaluate(q, a, b)
    assert actual == evaluate(q, b, a)
    assert [r["method"] for r in actual] == list(METHODS)
    decisions = {}
    for row, matrix in zip(actual, dense, strict=True):
        neg = matrix[:, ~np.eye(n, dtype=bool)].ravel()
        budget = len(neg) // 10_000
        cut = np.sort(neg)[-budget - 1]
        assert row["fa"] == budget == 4
        assert row["cut"] == pytest.approx(cut, abs=1e-13)
        hit = matrix.diagonal(axis1=1, axis2=2) > cut
        decisions[row["method"]] = hit
        assert row["ta"] == hit.sum()
    for row in actual:
        hit = decisions[row["method"]]
        for name in ("mean", "spread"):
            assert row["fixed_vs_" + name] == (hit & ~decisions[name]).sum()
            assert row["lost_vs_" + name] == (~hit & decisions[name]).sum()


def test_unattainable_strict_budget_rejected():
    a = np.tile([1.0, 0.0], (101, 1))
    with pytest.raises(ValueError, match="Tie"):
        evaluate(a[None], a, a[:, ::-1])
