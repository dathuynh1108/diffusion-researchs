"""Geometry and invariants of the unit-vector mirror descriptor."""

import numpy as np
import pytest

from face.studies import quality_mirror as mirror
from face.studies import quality_mirror_study as study


def _inputs():
    rng = np.random.default_rng(1819)
    x, y = rng.normal(size=(2, 20, 6, 17))
    return tuple(a / np.linalg.norm(a, axis=-1, keepdims=True) for a in (x, y))


def test_axis_is_minimum_uncentered_moment_direction_with_fixed_sign():
    x, _ = _inputs()
    u = mirror.least_axis(x)
    a = x.reshape(-1, len(u))
    cov = a.T @ a / len(a)
    assert u[np.argmax(abs(u))] > 0
    assert u @ cov @ u == pytest.approx(np.linalg.eigvalsh(cov)[0])


def test_independent_pair_at_a_time_formula_and_symmetry():
    x, y = _inputs()
    u = mirror.least_axis(x)
    z = mirror.encode(x, y, u)
    np.testing.assert_allclose(z, mirror.encode(y, x, u))
    np.testing.assert_allclose(np.linalg.norm(z, axis=-1), 1)
    for i, j in ((7, 3), (4, 5), (0, 0)):
        a, b = x[i, j], y[i, j]
        weight = (1 + a @ b) / 4
        target = weight * (a + b) / np.linalg.norm(a + b) + np.sqrt(1 - weight**2) * u
        np.testing.assert_allclose(z[i, j], target / np.linalg.norm(target))
        np.testing.assert_allclose(
            z[i, j], mirror.encode(a[None, None], b[None, None], u)[0, 0]
        )


def test_lift_is_exact_extra_coordinate_when_perpendicular():
    x, y = _inputs()
    x[..., 0] = 0
    y[..., 0] = 0
    u = np.eye(x.shape[-1])[0]
    methods = {k: v for k, v, _ in study._methods(x, y, u)}
    for name in ("orthogonal_513", "remove_axis", "negative"):
        ref = methods[name].reshape(120, -1)
        actual = methods["angular"].reshape(120, -1)
        np.testing.assert_allclose(actual @ actual.T, ref @ ref.T, atol=1e-12)
    assert methods["angular"].shape == x.shape
    assert methods["orthogonal_513"].shape[-1] == 18


def test_spectrum_entropy_centered_and_orthogonal_invariance():
    x, _ = _inputs()
    u = mirror.least_axis(x)
    summary = study.spectrum(x, u)
    assert summary["mean_norm"] ** 2 + summary["trace"] == pytest.approx(1)
    assert 1 < summary["effective_rank"] <= len(u)
    assert study.spectrum(-x, -u) == pytest.approx(summary)


def test_reject_degenerate_vectors():
    x, y = _inputs()
    with pytest.raises(ValueError, match="Antipodal"):
        mirror.geometry(x, -x)
    with pytest.raises(ValueError, match="axis"):
        mirror.encode(x, y, np.zeros(x.shape[-1]))
    with pytest.raises(ValueError, match="training"):
        mirror.least_axis(3 * x)
