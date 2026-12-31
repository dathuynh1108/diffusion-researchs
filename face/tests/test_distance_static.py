"""Independent stationary-distance and query-independence checks."""

import numpy as np
import pytest

from face.studies.distance_static import STATIC_METHODS, static_scores


def example():
    w = np.array([[1, 2, 0, 1], [5, 0, 1, 0], [2, 1, 3, 2]], dtype=np.float32)
    g = np.array([[0, 4, 0, 1], [4, 0, 2, 1], [0, 2, 0, 3], [1, 1, 3, 0]])
    return w, g


def test_direct_stationary_distance_for_every_alpha_and_hop():
    w, g = example()
    actual = static_scores(w, g)
    assert tuple(actual) == STATIC_METHODS
    for alpha, tag in ((0, "0"), (0.5, "05"), (1, "1")):
        q = g.sum(axis=1)
        corrected = g / np.outer(q, q) ** alpha
        chain = corrected / corrected.sum(1, keepdims=True)
        # Recover pi from stationarity, independently of the degree formula.
        system = np.vstack([chain.T - np.eye(len(g)), np.ones(len(g))])
        pi = np.linalg.lstsq(system, [0, 0, 0, 0, 1], rcond=None)[0]
        first = w / q**alpha
        first /= first.sum(axis=1, keepdims=True)
        for t in (1, 2, 3):
            p = first @ np.linalg.matrix_power(chain, t - 1)
            expected = -np.sum((p[:, None, :] - p[None, :, :]) ** 2 / pi, axis=2)
            matrix = actual[f"ref{t}_a{tag}"]
            assert matrix.dtype == np.float64
            assert matrix.max() == 0
            np.testing.assert_array_equal(matrix, matrix.T)
            np.testing.assert_array_equal(matrix.diagonal(), 0)
            np.testing.assert_allclose(matrix, expected, atol=1e-13)


def test_appending_queries_and_rescaling_endpoint_rows_leave_original_scores_fixed():
    w, g = example()
    before = static_scores(w, g)
    more = np.vstack([w * np.array([[2], [3], [4]]), [0, 0, 0, 1e8]])
    after = static_scores(more, g)
    for key in STATIC_METHODS:
        np.testing.assert_allclose(before[key], after[key][:3, :3], atol=1e-13)


def test_two_reference_swap_has_no_lazy_step_and_preserves_separation():
    # Each step swaps the two point masses. Laziness would erase their distance.
    actual = static_scores(np.eye(2), [[0, 2], [2, 0]])
    for matrix in actual.values():
        np.testing.assert_allclose(matrix, [[0, -4], [-4, 0]])


def test_no_implicit_repair_of_invalid_graphs_or_unattached_queries():
    w, g = example()
    with pytest.raises(ValueError, match="matching"):
        static_scores(w[:, 1:], g)
    with pytest.raises(ValueError, match="symmetric"):
        static_scores(w, np.triu(g))
    with pytest.raises(ValueError, match="positive row"):
        static_scores(w, np.zeros_like(g))
    w[0] = 0
    with pytest.raises(ValueError, match="positive row"):
        static_scores(w, g)
