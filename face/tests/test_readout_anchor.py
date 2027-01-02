"""Constrained spatial update against an explicit primal calculation."""

import numpy as np
import pytest

from face.studies import readout, readout_anchor


@pytest.mark.parametrize("shuffle", [False, True])
def test_protected_matches_primal_with_original_ridge(shuffle):
    n, views, d = 4, 3, 17
    m = n * 3 * views
    rng = np.random.default_rng(8180)
    x = rng.normal(size=(m + 2 * views, d))
    y = x @ rng.normal(size=(d, 5)) + np.arange(5)
    order = np.arange(m)
    if shuffle:
        order = np.random.default_rng(8177).permutation(order)
    centers = x[order].reshape(n, 3 * views, d).mean(1)
    project = np.eye(d) - np.linalg.pinv(centers) @ centers
    H = np.eye(m) - np.kron(np.eye(3 * n), np.ones((views, views)) / views)
    hx = H @ x[:m]
    alpha = 4 * np.linalg.norm(hx) ** 2 / m
    design = hx @ project
    coefficients = np.linalg.solve(
        design.T @ design + alpha * np.eye(d), design.T @ H @ y[:m]
    )
    expected = y - x @ project @ coefficients
    actual = readout_anchor.protected(x @ x[:m].T, y, n, views, shuffle)
    np.testing.assert_allclose(actual, expected, rtol=0, atol=1e-12)
    pooled_change = (y - actual)[order].reshape(n, 3 * views, -1).mean(1)
    np.testing.assert_allclose(pooled_change, 0, atol=1e-12)
    original = (y - actual)[:m].reshape(n, 3, views, -1)[:, 0]
    assert np.linalg.norm(original.mean(1)) > 1e-3


@pytest.mark.parametrize("shuffle", [False, True])
def test_validation_images_cannot_affect_protection_or_fit(shuffle):
    rng = np.random.default_rng(8181)
    x = rng.normal(size=(7, 3, 10, 5, 4))
    y = rng.normal(size=(7, 3, 10, 5))
    fit = [5, 1, 0, 6]
    val = [3, 2]

    def replay():
        block = readout.Inputs.build(x, y).block(fit, val)
        return readout_anchor.protected(block.space, block.y, len(fit), shuffle=shuffle)

    baseline = replay()
    x[val] += 0.9
    y[val] -= 0.7
    changed = replay()
    np.testing.assert_array_equal(baseline[:120], changed[:120])
    assert not np.allclose(baseline[120:], changed[120:])


def test_reject_incomplete_blocks_and_misordered_columns():
    x = np.random.default_rng(8182).normal(size=(70, 15))
    space = x @ x[:60].T
    y = np.ones((70, 4))
    for kernel, output in (
        (space[:, ::-1], y),
        (space[:-1], y[:-1]),
        (space[:, :-1], y),
        (space[:50], y[:50]),
    ):
        with pytest.raises(ValueError, match="blocks"):
            readout_anchor.protected(kernel, output, 2)
