"""Checks for the strength-matched reference graph control."""

import numpy as np
import pytest

from face.studies.connectivity import edges, reference_scores
from face.studies.path_audit import scores
from face.studies.topology_check import METHODS, PATHS, balance, compare, paths


def test_symmetric_scaling_preserves_support_and_restores_known_weights():
    graph = np.array([[0, 2, 1, 0], [2, 0, 4, 3], [1, 4, 0, 5], [0, 3, 5, 0.0]])
    factors = [0.1, 3, 4, 0.7]
    expected = graph * np.outer(factors, factors)
    result, steps, error = balance(graph, expected.sum(1))
    assert steps > 0 and error < 1e-8
    np.testing.assert_array_equal(result, result.T)
    np.testing.assert_array_equal(result > 0, graph > 0)
    np.testing.assert_allclose(result, expected, rtol=1e-8)


def test_impossible_strengths_raise_instead_of_retaining_partial_solution():
    graph = np.array([[0, 1], [1, 0]])
    with pytest.raises(RuntimeError, match="relative error"):
        balance(graph, np.array([1, 2]), max_steps=8)
    with pytest.raises(ValueError, match="positive strengths"):
        balance(graph, np.array([0, 1]))


def test_original_and_rewired_controls_match_existing_implementations():
    rng = np.random.default_rng(400)
    x = rng.normal(size=(64, 32))
    x /= np.linalg.norm(x, axis=1, keepdims=True)
    q, r = x[:16], x[16:]
    result, stats = compare(q, r, 10000)
    assert set(result) == set(METHODS)
    assert stats["max_relative_error"] < 1e-8
    assert stats["attempts"] == 10 * stats["edges"]
    assert stats["retained"] < stats["edges"]
    original, _ = scores(q, r)
    legacy, _ = reference_scores(q, r, 10000)
    for key in PATHS:
        np.testing.assert_allclose(result[f"original_{key}"], original[key], atol=1e-13)
    np.testing.assert_allclose(result["rewired_h3"], legacy["rewired_h3"], atol=1e-13)
    np.testing.assert_allclose(result["weighted_centroid"], legacy["weighted_centroid"])
    assert not np.allclose(result["rewired_h3"], result["balanced_h3"])
    w, g, _ = edges(q, r)
    unchanged, steps, _ = balance(g, g.sum(1))
    assert steps == 0
    for key, matrix in paths(w, unchanged, g.sum(1)).items():
        np.testing.assert_allclose(result[f"original_{key}"], matrix)
