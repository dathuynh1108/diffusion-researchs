"""Check compact projections on small paired synthetic views."""

import numpy as np
import pytest
from numpy.testing import assert_allclose, assert_array_equal

from face.reviews.teacher_study.analysis.compact_baselines import cross_encoder


def _views():
    rng = np.random.default_rng(583)
    x = rng.normal(size=(24, 5)) * [1, 2, 3, 4, 5]
    y = x @ rng.normal(size=(5, 5)) + rng.normal(size=x.shape)
    return x + np.arange(5), y - 13


def _regularized(x):
    cov = np.cov(x.T)
    return cov + np.eye(x.shape[1]) * 0.1 * np.linalg.eigvalsh(cov).mean()


def test_centering_and_ordered_pls_and_cca_directions():
    x, y = _views()
    before = x.copy(), y.copy()
    result = cross_encoder(x, y)
    assert_array_equal(x, before[0])
    assert_array_equal(y, before[1])
    assert set(result) == {"pls", "cca", "rrr"}
    d = x.shape[1]
    for matrix, offset in result.values():
        assert matrix.shape == (d, d)
        assert matrix.dtype == offset.dtype == np.float64
        assert_array_equal(offset, x.mean(axis=0))

    xy = np.cov(x.T, y.T)[:d, d:]
    for name, gx, gy in (
        ("pls", np.eye(d), np.eye(d)),
        ("cca", _regularized(x), _regularized(y)),
    ):
        basis, _ = result[name]
        assert_allclose(basis.T @ gx @ basis, np.eye(d), atol=1e-11)
        objective = basis.T @ xy @ np.linalg.solve(gy, xy.T @ basis)
        values = np.diag(objective)
        assert_allclose(objective, np.diag(values), atol=1e-10)
        assert np.all(np.diff(values) < 0)


def test_rrr_preserves_rank_k_ridge_prediction_inner_products():
    x, y = _views()
    matrix, offset = cross_encoder(x, y)["rrr"]
    centered = x - x.mean(axis=0)
    xy = centered.T @ (y - y.mean(axis=0)) / (len(x) - 1)
    ridge = np.linalg.solve(_regularized(x), xy)
    _, right = np.linalg.eigh(xy.T @ ridge)
    for k in range(1, x.shape[1] + 1):
        top = right[:, -k:]
        predicted = centered @ ridge @ top @ top.T
        compact = (x - offset) @ matrix[:, :k]
        assert_allclose(compact @ compact.T, predicted @ predicted.T, atol=1e-10)


def test_ridge_allows_rank_deficient_views():
    x = np.arange(15, dtype=float).reshape(3, 5)
    for projection, _ in cross_encoder(x, x[:, ::-1]).values():
        assert projection.shape == (5, 5)
        assert np.isfinite(projection).all()


@pytest.mark.parametrize(
    "invalid",
    [
        lambda x: x[:-1],
        lambda x: x.ravel(),
        lambda x: np.full_like(x, np.nan),
        np.zeros_like,
    ],
)
def test_invalid_views(invalid):
    x, y = _views()
    with pytest.raises(ValueError):
        cross_encoder(x, invalid(y))
