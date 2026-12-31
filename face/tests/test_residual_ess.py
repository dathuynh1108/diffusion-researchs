"""The effective directed pair count must be scale invariant for retained gains."""

import pytest
import torch

from face.losses import auxiliary


@pytest.mark.parametrize(
    ("mode", "count"),
    [("cosine_residual", 2), ("degree_residual", 2), ("residual", 2), ("pooled_positive", 10)],
)
def test_tiny_equal_gains_keep_their_effective_count(mode, count):
    # Two three-image identities, with one slightly stronger undirected edge.
    # The row rules retain 0→2 and 1→2. Pooling retains all ten weak edges.
    y = torch.arange(2).repeat_interleave(3)
    gram = torch.eye(6, dtype=torch.double)
    cfg = {"mode": mode, "epsilon": 0.25, "steps": [2, 3, 4]}
    _, tied = auxiliary(gram, y, cfg)
    assert tied["effective_pairs"].item() == 0

    gram[0, 1] = gram[1, 0] = 2e-7
    z = torch.linalg.cholesky(gram).requires_grad_()
    loss, stats = auxiliary(z, y, cfg)
    assert stats["weighted_pairs"].item() == count
    # Equal gains put the sum of squares below the log-probability floor.
    total = len(z) * stats["positive_gain"].item()
    assert 0 < total**2 / count < 1e-12
    assert stats["effective_pairs"].item() == pytest.approx(count)
    assert loss.item() == pytest.approx(1.0)
    assert not stats["effective_pairs"].requires_grad
