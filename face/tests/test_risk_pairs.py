"""No target image may contribute to the score for its own pair."""

import numpy as np
import pytest

from face.studies import risk_pairs as pairs


def _unit(x):
    return x / np.linalg.norm(x, axis=-1, keepdims=True)


def test_allocations_and_all_pairs():
    owners, order = pairs.allocation(1000, 10, "test")
    assert owners.shape == (992, 1) and len(np.unique(owners)) == 992
    np.testing.assert_array_equal(np.sort(order, 1), np.tile(np.arange(10), (992, 1)))
    assert not np.array_equal(owners, pairs.allocation(1000, 10, "val")[0])
    for k in (5, 10):
        groups = list(pairs.partitions(k))
        assert len({(i, j) for i, j, _ in groups}) == len(groups) == k * (k - 1) // 2
        for i, j, keep in groups:
            assert i < j and len(keep) == k - 2 and set(keep) == set(range(k)) - {i, j}


def test_heldout_pair_never_changes_its_own_support():
    z = _unit(np.random.default_rng(8).normal(size=(32, 5, 7)))
    indices = pairs.allocation(32, 5, "test")
    original = pairs.design(z, indices)
    changed = z.copy()
    # Change every owner's first two permuted photos, not only the focal owner.
    owners, order = indices
    changed[owners, order[:, :2]] *= -1
    updated = pairs.design(changed, indices)
    np.testing.assert_array_equal(original[0], updated[0])
    assert not np.allclose(updated[1], original[1])


def test_direct_markov_reconstruction_and_geometry():
    z = _unit(np.random.default_rng(22).normal(size=(16, 3, 7)))
    values = pairs.features(z)
    flat = z.reshape(48, -1)
    kernel = np.exp(8 * (flat @ flat.T - 1))
    np.fill_diagonal(kernel, 0)
    p = kernel / kernel.sum(1, keepdims=True)
    fourth = np.linalg.matrix_power(p, 4)
    for i, obs in enumerate(values):
        take = slice(3 * i, 3 * (i + 1))
        a = p[take, take]
        r = a.sum(1)
        t = np.linalg.matrix_power(a / r[:, None], 4)
        b = fourth[take, take]
        m = b.sum(1)
        q = np.linalg.matrix_power(a, 4).sum(1)
        kl = (t * np.log(t / (b / m[:, None]))).sum(1).mean()
        g = (z[i] @ z[i].T)[np.triu_indices(3, 1)]
        expected = [
            1 - g.mean(),
            1 - g.min(),
            1 - np.median(g),
            g.std(),
            np.log(r).mean(),
            np.log(r).std(),
            -np.log(m).mean(),
            ((m - q) / m).mean(),
            np.log(kl + 1e-15),
        ]
        np.testing.assert_allclose(obs, expected, rtol=1e-9, atol=1e-11)


def test_exact_decision_alignment_and_strict_cut():
    z = _unit(np.random.default_rng(23).normal(size=(18, 5, 11)))
    z[0] = np.eye(11)[:5]
    indices = pairs.allocation(18, 5, "test")
    expected = np.stack(
        [
            (z[indices][:, i] * z[indices][:, j]).sum(1) <= 0
            for i, j, _ in pairs.partitions(5)
        ]
    )
    n = int(((z @ z.swapaxes(1, 2))[:, *np.triu_indices(5, 1)] > 0).sum())
    actual = pairs.targets(z, indices, 0, n)
    np.testing.assert_array_equal(actual, expected)
    with pytest.raises(ValueError, match="disagree"):
        pairs.targets(z, indices, 0, n + 1)
    with pytest.raises(ValueError, match="unit"):
        pairs.features(z[:16] * 0)
    with pytest.raises(ValueError, match="complete"):
        pairs.features(z)
