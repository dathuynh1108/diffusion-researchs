"""Reference-only degrees, tie handling and dense equivalents on synthetic inputs."""

import numpy as np
import pytest
from face.reviews.teacher_study.analysis.cfp import unit
from face.reviews.teacher_study.analysis.gallery_graph import scores
from numpy.testing import assert_allclose, assert_array_equal


def _dense_links(similarity: np.ndarray) -> np.ndarray:
    """Independent row-by-row implementation of the original top-30 rule."""
    matrix = np.zeros_like(similarity)
    for row, values in enumerate(similarity):
        chosen = sorted(range(len(values)), key=lambda j: -values[j])[:30]
        matrix[row, chosen] = np.exp(values[chosen] / 0.07)
    return matrix


def test_static_depth_against_dense_walks():
    rng = np.random.default_rng(270)
    q, r = (unit(rng.normal(size=(n, 12))) for n in (8, 47))
    results = scores(q, r)
    assert set(results) == {"h2", "h3", "centroid", "second"}
    links = _dense_links(q @ r.T)
    similarity = r @ r.T
    np.fill_diagonal(similarity, -np.inf)
    directed = _dense_links(similarity)
    graph = np.maximum(directed, directed.T)
    degree = graph.sum(1, keepdims=True)
    entry = links / links.sum(1, keepdims=True)
    jump = graph / degree
    exit_links = links.T / degree
    for name, transition in (
        ("h2", entry @ exit_links),
        ("h3", entry @ jump @ exit_links),
    ):
        expected = np.sqrt(transition * transition.T)
        assert_allclose(results[name], expected, rtol=1e-13, atol=1e-14)
    centers = unit(links @ r)
    assert_allclose(results["centroid"], centers @ centers.T, atol=1e-14)
    assert_array_equal(results["second"], np.sort(q @ r.T, axis=1)[:, -2])

    subset = scores(q[:3], r)
    for key in ("h2", "h3", "centroid"):
        assert results[key].dtype == np.float64
        assert_allclose(subset[key], results[key][:3, :3], atol=1e-14)
        assert_allclose(results[key], results[key].T, atol=1e-14)
    assert_allclose(subset["second"], results["second"][:3], atol=1e-14)


def test_second_counts_distinct_rows_and_top_k_ties_follow_reference_order():
    r = np.eye(33)[:32]
    q = np.eye(33)[[32, 0, 31]]
    # The orthogonal endpoint sees tied similarities and chooses rows 0..29.
    values = scores(q, r)
    assert values["centroid"][0, 1] > values["centroid"][0, 2]
    assert_array_equal(values["second"], [0, 0, 0])
    r[1] = r[0]
    assert_array_equal(scores(q, r)["second"], [0, 1, 0])


def test_reject_too_few_references_and_undefined_directions():
    x = np.eye(32)
    with pytest.raises(ValueError, match="more than 30"):
        scores(x[:1], x[:30])
    with pytest.raises(ValueError, match="unit"):
        scores(np.zeros((1, 32)), x)
    r = np.tile([x[0], -x[0]], (16, 1))
    with pytest.raises(ValueError, match="centroid"):
        scores(x[1:2], r)
