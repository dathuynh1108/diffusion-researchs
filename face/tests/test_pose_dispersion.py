import numpy as np
import pytest
import torch

from face.studies import pose_dispersion as dispersion


def test_both_statistics_and_gradients_match_autograd():
    x = np.random.default_rng(7).normal(size=(19, 4, 12))
    pairs = dispersion.neighbors(x, 8)
    assert not np.any(pairs == np.arange(len(x))[:, None])
    stats, grads = dispersion.derivatives(x, pairs)
    w = torch.eye(12, dtype=torch.float64, requires_grad=True)
    z = torch.nn.functional.normalize(torch.from_numpy(x) @ w, dim=-1)
    scores = z[:, None] @ z[pairs].transpose(-2, -1)
    for i, value in enumerate(
        (scores.mean(), scores.var(dim=(-2, -1), correction=0).mean())
    ):
        assert value.item() == pytest.approx(stats[i])
        grad = torch.autograd.grad(value, w, retain_graph=True)[0]
        np.testing.assert_allclose(grad.numpy(), grads[i], atol=1e-12, rtol=0)


def test_constant_photos_and_invalid_edges():
    x = np.random.default_rng(1).normal(size=(5, 1, 7)).repeat(4, axis=1)
    stats, gradients = dispersion.derivatives(x, dispersion.neighbors(x, 2))
    assert stats[1] == pytest.approx(0)
    np.testing.assert_allclose(gradients[1], 0, atol=1e-12)
    with pytest.raises(ValueError):
        dispersion.derivatives(x, np.arange(5)[:, None])
    with pytest.raises(ValueError):
        dispersion.neighbors(x, 5)
