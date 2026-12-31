"""Synthetic checks for inductive reference features and graph alignment."""

import numpy as np
import pytest
from face.reviews.teacher_study.analysis.cfp import unit
from face.reviews.teacher_study.analysis.state_kernel import project
from face.studies import path_audit, routing_depth
from face.studies.connectivity import edges
from numpy.testing import assert_allclose, assert_array_equal


@pytest.mark.parametrize("m", [2, 9, 31, 47])
def test_shapes_and_static_scores(m):
    rng = np.random.default_rng(903)
    q, r = (unit(rng.normal(size=(n, 12))) for n in (7, m))
    result = project(q, r)
    assert set(result) == {
        "second",
        "center",
        "top",
        "overlap",
        "degree",
        "diffuse",
        "shuffled",
    }
    similarity = q @ r.T
    assert_array_equal(result["second"], np.sort(similarity, axis=1)[:, -2])
    assert_array_equal(result["top"], r[similarity.argmax(axis=1)])
    for name, values in result.items():
        assert values.dtype == np.float64
        if name != "second":
            assert values.shape == (len(q), 12 if name in ("center", "top") else m)
            assert_allclose(np.linalg.norm(values, axis=1), 1, atol=1e-14)
    k = min(30, m - 1)
    assert_array_equal((result["overlap"] > 0).sum(axis=1), k)
    original, _ = routing_depth.scores(q, r, k)
    for key, expected in [
        ("center", original["centroid"]),
        ("degree", path_audit.unit(original["h2_static"])),
    ]:
        assert_allclose(result[key] @ result[key].T, expected, atol=1e-14)


def test_graph_walk_and_conjugation_keep_the_same_entry():
    rng = np.random.default_rng(797)
    q, r = (unit(rng.normal(size=(n, 14))) for n in (6, 43))
    result = project(q, r)
    links, graph, _ = edges(q, r)
    root = np.sqrt(graph.sum(1))
    step = graph / root[:, None] / root[None, :]
    entry = unit(links / root)
    order = np.random.default_rng(4507).permutation(len(r))
    assert_allclose(result["overlap"], unit(links), atol=1e-14)
    assert_allclose(result["degree"], entry, atol=1e-14)
    for name, kernel in (("diffuse", step), ("shuffled", step[np.ix_(order, order)])):
        expected = unit(entry @ (np.eye(len(r)) + kernel) / 2)
        assert_allclose(result[name], expected, atol=1e-14)
    assert not np.allclose(result["shuffled"], result["diffuse"])
    original, _ = path_audit.scores(q, r)
    overlap = result["overlap"]
    assert_allclose(overlap @ overlap.T, original["link_cosine"], atol=1e-14)
    # Applying the walk at both endpoints adds a second H3 and an H4 term.
    h2 = entry @ entry.T
    h3 = entry @ step @ entry.T
    h4 = entry @ step @ step @ entry.T
    assert_allclose(path_audit.unit(h2 + h3), original["inductive_lazy"], atol=1e-14)
    gram = result["diffuse"] @ result["diffuse"].T
    assert_allclose(gram, path_audit.unit(h2 + 2 * h3 + h4), atol=1e-14)
    assert not np.allclose(gram, original["inductive_lazy"])


def test_query_independence_and_reference_permutation():
    rng = np.random.default_rng(187)
    q, r = (unit(rng.normal(size=(n, 10))) for n in (8, 37))
    result = project(q, r)
    selected = [5, 0, 5]
    for key, value in project(q[selected], r).items():
        assert_allclose(value, result[key][selected], atol=1e-14)
    # The fixed shuffle is defined by slot index. Only the true graph must
    # track a change to the input ordering of the references.
    order = rng.permutation(len(r))
    permuted = project(q, r[order])
    for key in ("top", "center", "second"):
        assert_allclose(permuted[key], result[key], atol=1e-14)
    for key in ("overlap", "degree", "diffuse"):
        assert_allclose(permuted[key], result[key][:, order], atol=1e-14)


def test_reference_ties_and_invalid_directions():
    refs = np.eye(4)
    q = unit(np.ones((1, 4)))
    result = project(q, refs)
    assert_array_equal(result["top"], refs[:1])
    assert_array_equal(result["second"], [0.5])
    assert_array_equal(result["overlap"] > 0, [[True, True, True, False]])
    with pytest.raises(ValueError, match="two references"):
        project(q, refs[:1])
    with pytest.raises(ValueError, match="unit"):
        project(q * 0, refs)
    with pytest.raises(ValueError, match="dimension"):
        project(q, refs[:, :3])
