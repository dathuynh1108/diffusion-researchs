"""Synthetic controls for the one-step retention intervention."""

import numpy as np
import pytest
import torch

from face.studies import image_bound, risk_kernel


def _reference(batch):
    """Build both conditional kernels directly from NumPy affinities."""
    n, k, d = batch.shape
    x = batch.reshape(-1, d).astype(np.float64)
    x /= np.linalg.norm(x, axis=1, keepdims=True)
    kernel = np.exp(8 * (x @ x.T))
    np.fill_diagonal(kernel, 0)
    labels = np.repeat(np.arange(n), k)
    same = labels[:, None] == labels[None, :]

    def normalize(w):
        return w / w.sum(1, keepdims=True)

    original = normalize(kernel)
    p = (original * same).sum(1).reshape(n, k)
    means = np.repeat(np.mean(p, axis=1), k)[:, None]
    teacher = normalize(kernel * same)
    negative = normalize(kernel * ~same)
    modified = means * teacher + (1 - means) * negative
    end = np.linalg.matrix_power(modified, 4) * same
    stayed = np.linalg.matrix_power(modified * same, 4)
    u = np.linalg.matrix_power(teacher, 4)[same].reshape(n, k, k)

    def kl(endpoint):
        s = normalize(endpoint)[same].reshape(n, k, k)
        return (u * np.log(u / s)).sum(-1)

    return (
        original,
        modified,
        same,
        {
            "flat_kl4": kl(end),
            "flat_stay": kl(stayed),
            "flat_m4": end.sum(1).reshape(n, k),
            "sd_log_p": np.repeat(np.log(p).std(axis=1, keepdims=True), k, axis=1),
        },
    )


@pytest.mark.parametrize("k", [3, 8])
def test_matches_original_and_independent_modified_kernels(k):
    x = np.random.default_rng(429).normal(size=(16, k, 64)).astype(np.float32)
    original, modified, same, expected = _reference(x)
    flat = risk_kernel.flatten(torch.from_numpy(original), k).numpy()
    np.testing.assert_allclose(flat, modified, atol=1e-15, rtol=1e-13)
    np.testing.assert_allclose(flat.sum(1), 1, atol=1e-15, rtol=0)
    assert not flat.diagonal().any()
    for mask in (same, ~same):
        old, new = original * mask, flat * mask
        before, after = old.sum(1), new.sum(1)
        means = np.repeat(before.reshape(-1, k).mean(1), k)
        np.testing.assert_allclose(after, means, atol=1e-15, rtol=0)
        np.testing.assert_allclose(
            old / before[:, None], new / after[:, None], atol=1e-15, rtol=0
        )

    raw = image_bound.bounds(x)[4]
    expected.update(kl4=raw["conditional_kl"], stay=raw["stay_kl"], m4=raw["m"])
    results = risk_kernel.measure(x)
    assert results.keys() == expected.keys()
    for key, value in results.items():
        assert value.shape == (16, k) and value.dtype == np.float64
        np.testing.assert_allclose(value, expected[key], atol=2e-14, rtol=1e-12)
    assert np.max(np.abs(results["flat_stay"])) < 1e-25
    assert np.max(results["flat_kl4"]) > 1e-6
    assert not np.allclose(results["flat_m4"], results["m4"])


def test_uniform_retention_preserves_nonzero_reentry_effect():
    # All rows have identical retention. Reentry still changes the self mass.
    result = risk_kernel.measure(np.eye(12).reshape(4, 3, 12))
    for key in ("kl4", "stay", "m4"):
        np.testing.assert_allclose(result[key], result["flat_" + key], atol=1e-15)
    assert result["kl4"].min() > 1e-6
    assert result["m4"].min() > (2 / 11) ** 4
    assert result["stay"].max() < 1e-25
    assert result["sd_log_p"].max() < 1e-15


def test_tiny_kl_and_noncontiguous_owner_permutation():
    rng = np.random.default_rng(7812)
    x = rng.normal(size=(5, 8, 32)) + 8 * rng.normal(size=(5, 1, 32))
    result = risk_kernel.measure(x)
    assert 0 < result["kl4"].mean() < 1e-8
    reversed_batch = risk_kernel.measure(x[::-1, ::-1])
    for key, values in result.items():
        assert np.isfinite(values).all() and values.min() >= 0
        np.testing.assert_allclose(
            reversed_batch[key], values[::-1, ::-1], atol=1e-15, rtol=1e-10
        )


@pytest.mark.parametrize(
    "x",
    [
        np.zeros((2, 3, 2)),
        np.ones((2, 2, 2)),
        np.ones((1, 8, 1)),
        np.full((2, 3, 1), np.nan),
        np.ones((2, 3, 1), dtype=np.int32),
    ],
)
def test_reject_invalid_graphs(x):
    with pytest.raises(ValueError):
        risk_kernel.measure(x)


def test_flatten_requires_two_defined_conditionals():
    with pytest.raises(ValueError, match="both groups"):
        risk_kernel.flatten(torch.eye(6, dtype=torch.float64), 3)
