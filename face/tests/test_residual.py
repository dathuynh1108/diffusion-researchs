"""Independent value and stop-gradient checks for the residual positive losses."""

import pytest
import torch
import torch.nn.functional as F

from face.losses import auxiliary

MODES = ("residual", "cosine_residual")


def recipe(mode):
    if mode == "cosine_residual":
        return {"mode": mode, "epsilon": 0.25, "steps": [1], "weights": [1.0]}
    return {"mode": mode, "epsilon": 0.25, "steps": [2, 3, 4], "weights": [1 / 3] * 3}


def reference_weights(unit, labels, mode):
    """Compute each identity separately so no cross-class term can enter the reference."""
    weights = unit.new_zeros(len(labels), len(labels))
    for label in labels.unique():
        indices = (labels == label).nonzero().flatten()
        if len(indices) < 3:
            continue
        group = unit[indices]
        one = (8 * (group @ group.T)).fill_diagonal_(-torch.inf).softmax(1)
        if mode == "residual":
            target = torch.zeros_like(one)
            for t in (2, 3, 4):
                walk = torch.linalg.matrix_power(one, t).fill_diagonal_(0)
                target += walk / walk.sum(1, keepdim=True) / 3
        else:
            target = torch.ones_like(one).fill_diagonal_(0) / (len(group) - 1)
        diff = target - one
        weights[indices[:, None], indices] = diff.masked_fill(diff <= 1e-7, 0)
    return weights


@pytest.mark.parametrize("mode", MODES)
def test_residual_value_and_analytic_gradient(mode):
    # Unequal class sizes and interleaved IDs expose row-wise or per-class averaging.
    labels = torch.tensor([9, 2, 9, 1, 2, 5, 9, 1, 2, 9, 2, 2])
    z = torch.randn(12, 7, generator=torch.Generator().manual_seed(73), dtype=torch.double)
    unit = F.normalize(z)
    w = reference_weights(unit, labels, mode)
    assert w.sum() > 0
    expected = (w * (1 - unit @ unit.T)).sum() / w.sum()
    # For detached directed weights each vector participates on both axes.
    du = -((w + w.T) @ unit) / w.sum()
    expected_grad = (du - unit * (du * unit).sum(1, keepdim=True)) / z.norm(dim=1, keepdim=True)

    z.requires_grad_()
    loss, stats = auxiliary(z, labels, recipe(mode))
    grad = torch.autograd.grad(loss, z)[0]
    torch.testing.assert_close(loss, expected, rtol=1e-9, atol=1e-12)
    torch.testing.assert_close(grad, expected_grad, rtol=1e-9, atol=1e-12)
    assert torch.count_nonzero(grad[(labels == 5) | (labels == 1)]) == 0
    assert all(not v.requires_grad and torch.isfinite(v).all() for v in stats.values())
    assert stats["weighted_pairs"] == w.count_nonzero()
    assert stats["positive_gain"].item() == pytest.approx(float(w.sum() / len(z)))


@pytest.mark.parametrize("mode", MODES)
@pytest.mark.parametrize("labels", [[0], [0, 1, 2], [0, 0, 1, 1], [0] * 8 + [1] * 8])
def test_empty_or_tied_positive_weights_are_differentiable_zero(mode, labels):
    # Orthogonal features make distances nonzero even when all positives are tied.
    z = torch.eye(len(labels), dtype=torch.bfloat16, requires_grad=True)
    with torch.autocast("cpu", dtype=torch.bfloat16):
        loss, stats = auxiliary(z, torch.tensor(labels), recipe(mode))
    grad = torch.autograd.grad(loss, z)[0]
    assert loss.dtype == torch.float32 and loss.item() == 0
    assert torch.isfinite(grad).all() and torch.count_nonzero(grad) == 0
    assert all(torch.isfinite(v).all() for v in stats.values())
    assert stats["weighted_pairs"] == stats["positive_gain"] == 0


@pytest.mark.parametrize("mode", MODES)
@pytest.mark.parametrize("option", ["alpha", "gamma", "lazy", "self_loops"])
def test_residual_rejects_incompatible_graph_settings(mode, option):
    with pytest.raises(ValueError):
        auxiliary(torch.eye(4), torch.zeros(4, dtype=torch.long), {**recipe(mode), option: 1})
