"""Explicit per-identity references for the supplementary projection controls."""

import numpy as np
import pytest
from numpy.testing import assert_allclose, assert_array_equal

from face.reviews.teacher_study.analysis.compact_head import CompactHead
from face.studies import camera_controls, metric_head


@pytest.fixture(params=[(3, 12, 4), (65, 16, 8)])
def training(request):
    n, d, width = request.param
    rng = np.random.default_rng(917)
    x = rng.normal(size=(n, 32, d)) + rng.normal(size=(n, 1, d)) + 0.4
    x = (x / np.linalg.norm(x, axis=2, keepdims=True)).astype(np.float32)
    x.flags.writeable = False
    return x, metric_head.fit([x], width=width)["pca"]


def _reference(x, axes):
    d, width = axes.shape
    h = np.eye(32) - np.ones((32, 32)) / 32
    rows = {key: [] for key in ("within", "knn", "residual", "soft_residual")}
    for owner in x.astype(float):
        owner /= np.linalg.norm(owner, axis=1, keepdims=True)
        cosine = owner @ owner.T
        q = np.zeros_like(cosine)
        for i in range(32):
            others = [j for j in range(32) if i != j]
            order = sorted(others, key=lambda j: -cosine[i, j])
            q[i, order[:7]] = 1 / 7
        p = np.exp(cosine / 0.07)
        np.fill_diagonal(p, 0)
        p /= p.sum(1, keepdims=True)
        rows["within"].append(h @ owner)
        rows["knn"].append(h @ q @ owner)
        rows["residual"].append((np.eye(32) - q) @ owner)
        rows["soft_residual"].append((np.eye(32) - p) @ owner)

    def normalized(samples):
        a = np.vstack(samples)
        return (a.T @ a) / (a**2).sum()

    centered = rows.pop("within")
    w = normalized(centered)
    expected = {}
    for key, samples in rows.items():
        s = (2 * w + normalized(samples)) / 3
        metric = np.eye(width) + 0.1 * d * axes.T @ s @ axes
        u, sigma, _ = np.linalg.svd(metric)
        expected[key] = axes @ u @ np.diag(sigma**-0.5) @ u.T
    _, _, vt = np.linalg.svd(np.vstack(centered), full_matrices=False)
    expected["nap"] = (np.eye(d) - vt[:7].T @ vt[:7]) @ axes
    return expected


def test_heads_match_explicit_formulas(training):
    x, pca = training
    actual = camera_controls.controls(x, pca)
    expected = _reference(x, pca.matrix.astype(float))
    assert actual.keys() == expected.keys()
    for key, head in actual.items():
        assert isinstance(head, CompactHead)
        assert head.matrix.shape == pca.matrix.shape
        assert_array_equal(head.offset, pca.offset)
        assert_allclose(head.matrix, expected[key], rtol=1e-6, atol=2e-8)
        encoded = head.encode(x[0, 0])
        assert_allclose(np.linalg.norm(encoded), 1, atol=1e-6)


def test_knn_excludes_self_for_duplicate_views_and_breaks_ties_by_order():
    x = np.ones((1, 32, 12)) / np.sqrt(12)
    q = camera_controls._knn(x)[0]
    for i in range(32):
        expected = [j for j in range(32) if j != i][:7]
        assert_array_equal(np.flatnonzero(q[i]), expected)
        assert_array_equal(q[i, expected], np.full(7, 1 / 7))


def test_requires_complete_unit_training_groups():
    pca = CompactHead(np.eye(12, 4), np.zeros(12))
    with pytest.raises(ValueError, match="32"):
        camera_controls.controls(np.ones((1, 31, 12)), pca)
    with pytest.raises(ValueError, match="unit"):
        camera_controls.controls(np.ones((1, 32, 12)), pca)
