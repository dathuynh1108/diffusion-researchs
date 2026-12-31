"""Independent transition-matrix checks for short and long diffusion horizons."""

import numpy as np
import pytest

from face.studies.distance_mechanism import components
from face.studies.distance_static import static_scores

HORIZONS = (2, 4, 8, 16, 32, 64, 128)


@pytest.fixture(scope="module")
def walks():
    # Two loosely connected triangles keep t=128 measurable. Unequal edge
    # weights make the uncorrected and both corrected stationary laws distinct.
    g = np.zeros((6, 6))
    g[0, 1], g[1, 2], g[0, 2] = 2, 3, 8
    g[3, 4], g[4, 5], g[3, 5] = 7, 1, 4
    g[2, 3] = 0.075
    g += g.T
    w = np.array([[1, 6, 0, 0, 0, 0], [4, 0, 1, 0, 0, 0], [0, 0, 0, 1, 2, 5]], dtype=float)
    early = components(w, g)
    late = components(w, g, late=True)
    assert not (early.keys() & late.keys())
    assert set(late) == {
        f"{method}{t}_a{tag}"
        for method in ("dd", "ref")
        for t in (32, 64, 128)
        for tag in ("0", "05", "1")
    }
    return w, g, early | late, static_scores(w, g)


def _chain(weights, alpha):
    degree = weights.sum(axis=1)
    corrected = weights / np.outer(degree, degree) ** alpha
    p = corrected / corrected.sum(axis=1, keepdims=True)
    # Solve pi P = pi and sum(pi) = 1 directly, without using normalized degree.
    system = p.T - np.eye(len(p))
    system[-1] = 1
    pi = np.linalg.solve(system, np.r_[np.zeros(len(p) - 1), 1])
    assert (pi > 0).all()
    np.testing.assert_allclose(pi @ p, pi)
    if alpha:
        assert not np.allclose(pi, degree / degree.sum())
    return p, pi


def _direct_distance(rows, pi):
    return -(((rows[:, None] - rows[None, :]) ** 2) / pi).sum(axis=2)


@pytest.mark.parametrize(("alpha", "tag"), [(0, "0"), (0.5, "05"), (1, "1")])
def test_full_and_reference_only_walks_against_direct_markov_powers(walks, alpha, tag):
    w, g, actual, static = walks
    n = len(w)
    full, pi = _chain(np.block([[np.zeros((n, n)), w], [w.T, g]]), alpha)
    ref, rho = _chain(g, alpha)
    first = w / g.sum(axis=1) ** alpha
    first /= first.sum(axis=1, keepdims=True)
    assert not np.allclose(pi[n:] / pi[n:].sum(), rho)
    for t in HORIZONS:
        rows = np.linalg.matrix_power(full, t)[:n]
        extension = first @ np.linalg.matrix_power(ref, t - 1)
        for method, result, expected in (
            ("dd", actual, _direct_distance(rows, pi)),
            ("ref", static if t == 2 else actual, _direct_distance(extension, rho)),
        ):
            score = result[f"{method}{t}_a{tag}"]
            assert score.dtype == np.float64 and score.min() < -1e-3
            assert score.max() == 0
            np.testing.assert_allclose(score, score.T, atol=1e-14)
            np.testing.assert_allclose(score, expected, atol=2e-12, rtol=2e-12)


@pytest.mark.parametrize(("alpha", "tag"), [(0, "0"), (0.5, "05"), (1, "1")])
def test_two_step_components_use_uncentered_overlap_and_candidate_norm(walks, alpha, tag):
    w, g, actual, _ = walks
    n = len(w)
    p, pi = _chain(np.block([[np.zeros((n, n)), w], [w.T, g]]), alpha)
    rows = (p @ p)[:n]
    cross = (rows[:, None] * rows[None, :] / pi).sum(axis=2)
    norm = (rows**2 / pi).sum(axis=1)
    assert np.ptp(norm) > 0.01
    negative = np.tile(-norm, (n, 1))
    angular = cross / np.sqrt(np.outer(norm, norm))
    np.testing.assert_allclose(actual[f"cross_a{tag}"], cross, atol=2e-12)
    np.testing.assert_allclose(actual[f"negative_norm_a{tag}"], negative, atol=2e-12)
    np.testing.assert_allclose(actual[f"angular_a{tag}"], angular, atol=2e-12)
    np.testing.assert_allclose(actual[f"angular_a{tag}"].diagonal(), 1)
    np.testing.assert_allclose(actual[f"dd2_a{tag}"], 2 * cross + negative + negative.T, atol=2e-12)
