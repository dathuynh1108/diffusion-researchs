"""Direct small-chain references for the block diffusion computation."""

import numpy as np
import pytest

from face.studies.connectivity import edges, kernels
from face.studies.diffusion_distance import full_scores, scores


def _direct(w, g, alpha):
    n = len(w)
    k = np.block([[np.zeros((n, n)), w], [w.T, g]])
    d = k.sum(axis=1)
    corrected = k / np.outer(d, d) ** alpha
    p = corrected / corrected.sum(axis=1, keepdims=True)
    # Solve for stationarity independently of the implementation's degree formula.
    system = np.vstack([p.T - np.eye(len(p)), np.ones(len(p))])
    pi = np.linalg.lstsq(system, np.r_[np.zeros(len(p)), 1.0], rcond=None)[0]
    np.testing.assert_allclose(pi @ p, pi)
    result = {}
    for t in (1, 2, 3):
        rows = np.linalg.matrix_power(p, t)[:n]
        diff = rows[:, None, :] - rows[None, :, :]
        result[f"dd{t}"] = -(diff**2 / pi).sum(axis=2)
    # Enumerate path interiors explicitly, with no query in either position.
    h3 = np.zeros((n, n))
    for i in range(n, len(p)):
        for j in range(n, len(p)):
            h3 += p[:n, i, None] * p[i, j] * p[j, :n]
    result["h3"] = h3
    result["sym"] = np.sqrt(h3 * h3.T)
    return result


def test_all_scores_against_explicit_full_chain_and_stationary_distribution():
    w = np.array([[2, 0, 3, 1], [0, 9, 1, 0], [1, 4, 2, 0]], dtype=np.float32)
    g = np.array([[0, 4, 0, 1], [4, 0, 8, 0], [0, 8, 0, 2], [1, 0, 2, 0]])
    actual = full_scores(w, g)
    assert len(actual) == 15
    for alpha, tag in ((0, "0"), (0.5, "05"), (1, "1")):
        for key, expected in _direct(w, g, alpha).items():
            value = actual[f"{key}_a{tag}"]
            assert value.dtype == np.float64
            np.testing.assert_allclose(value, expected, rtol=1e-12, atol=1e-13)
            if key.startswith("dd"):
                np.testing.assert_allclose(value, value.T, atol=1e-14)
                assert (value <= 0).all() and not value.diagonal().any()


def test_embedding_api_reproduces_original_h3_and_uses_requested_k():
    z = np.random.default_rng(8).normal(size=(24, 13))
    z /= np.linalg.norm(z, axis=1, keepdims=True)
    q, r = z[:9], z[9:]
    w, g, _ = edges(q, r, k=4)
    qr, rr, rq = kernels(w, g)
    actual = scores(q, r, k=4)
    np.testing.assert_allclose(actual["h3_a0"], (qr @ rr) @ rq)
    for key, expected in full_scores(w, g).items():
        np.testing.assert_allclose(actual[key], expected)


def test_full_walk_keeps_query_returns_even_without_reference_edges():
    # Two distinct two-state components. Every step is deterministic. Removing
    # paths through queries would make t=3 distances vanish on this graph.
    out = full_scores(np.eye(2), np.zeros((2, 2)))
    for tag in ("0", "05", "1"):
        assert not out[f"h3_a{tag}"].any()
        for t in (1, 2, 3):
            np.testing.assert_array_equal(out[f"dd{t}_a{tag}"], [[0, -8], [-8, 0]])


@pytest.mark.parametrize(
    ("w", "g"),
    [
        ([[1, 1]], [[0, 1], [0, 0]]),
        ([[1, 1]], np.eye(2)),
        ([[0, 0]], [[0, 1], [1, 0]]),
        ([[1, 0]], np.zeros((2, 2))),
        ([[1, -1]], np.zeros((2, 2))),
        ([[np.nan, 1]], np.zeros((2, 2))),
        ([[1, 1]], np.zeros((3, 3))),
    ],
)
def test_reject_invalid_weight_matrices(w, g):
    with pytest.raises(ValueError):
        full_scores(w, g)
