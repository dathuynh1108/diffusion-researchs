"""CPU checks for the stationary positive control without finite walks."""

import pytest
import torch
import torch.nn.functional as F

from face.losses import auxiliary
from face.studies.residual_probe import rules

GRAPH = {"mode": "degree_residual", "epsilon": 0.25, "steps": [1], "weights": [1.0]}


@pytest.mark.parametrize("dtype", [torch.float32, torch.float64])
def test_degree_matches_probe_and_detached_analytic_gradient(dtype):
    rng = torch.Generator().manual_seed(904)
    z = torch.randn(24, 11, dtype=dtype, generator=rng)
    y = torch.arange(3).repeat_interleave(8)
    unit = F.normalize(z).view(3, 8, -1)
    cosine = unit @ unit.transpose(1, 2)
    w = rules(cosine)["Degree"]
    expected = (w * (1 - cosine)).sum()
    # The probe symmetrizes directed residuals and normalizes globally.
    du = -2 * w @ unit
    tangent = du - unit * (du * unit).sum(2, keepdim=True)
    expected_grad = tangent.flatten(0, 1) / z.norm(dim=1, keepdim=True)

    value, stats = auxiliary(z.requires_grad_(), y, GRAPH)
    grad = torch.autograd.grad(value, z)[0]
    tol = {"atol": 2e-7, "rtol": 2e-5} if dtype == torch.float32 else {"atol": 1e-12, "rtol": 1e-9}
    torch.testing.assert_close(value, expected, **tol)
    torch.testing.assert_close(grad, expected_grad, **tol)
    assert stats["weighted_pairs"] > 0 and stats["positive_gain"] > 0


def test_degree_matches_deep_walk_after_diagonal_removal(monkeypatch):
    rng = torch.Generator().manual_seed(38)
    z = torch.randn(9, 13, dtype=torch.double, generator=rng, requires_grad=True)
    y = torch.tensor([9, 5, 9, 4, 5, 9, 9, 5, 5])
    # Two nonuniform four-view groups plus an isolated row.
    graph = dict(GRAPH, epsilon=1.0)
    deep = dict(graph, mode="residual", steps=[4096])
    reference, _ = auxiliary(z, y, deep)
    assert reference.item() > 0

    def forbidden(*_args):
        pytest.fail("Degree weighting should not take matrix powers")

    monkeypatch.setattr("face.losses.powers", forbidden)
    degree, _ = auxiliary(z, y, graph)
    torch.testing.assert_close(degree, reference, atol=1e-12, rtol=1e-9)
    actual_grad = torch.autograd.grad(degree, z)[0]
    expected_grad = torch.autograd.grad(reference, z)[0]
    torch.testing.assert_close(actual_grad, expected_grad, atol=1e-12, rtol=1e-9)
    assert actual_grad[3].count_nonzero() == 0


def test_degree_invariant_to_relabeling_permutation_and_positive_scaling():
    rng = torch.Generator().manual_seed(21)
    z = torch.randn(12, 7, dtype=torch.double, generator=rng, requires_grad=True)
    y = torch.tensor([8, 2, 2, 1, 7, 8, 1, 2, 8, 7, 1, 8])
    order = torch.randperm(len(z), generator=rng)
    scales = torch.arange(1, len(z) + 1)[:, None]
    original, _ = auxiliary(z, y, GRAPH)
    permuted, _ = auxiliary((z * scales)[order], (13 - y)[order], GRAPH)
    torch.testing.assert_close(original, permuted)
    grad = torch.autograd.grad(original, z)[0]
    torch.testing.assert_close(grad, torch.autograd.grad(permuted, z)[0])
    assert grad[y == 7].count_nonzero() == 0


@pytest.mark.parametrize("labels", [[0], [0, 1, 2], [0, 0, 1, 1], [0] * 8])
def test_degree_has_differentiable_zero_for_ties_pairs_and_singletons(labels):
    z = torch.eye(len(labels), dtype=torch.bfloat16, requires_grad=True)
    with torch.autocast("cpu", dtype=torch.bfloat16):
        loss, stats = auxiliary(z, torch.tensor(labels), GRAPH)
    assert loss.dtype == torch.float32 and loss.item() == 0
    assert torch.autograd.grad(loss, z)[0].count_nonzero() == 0
    assert all(not v.requires_grad and torch.isfinite(v).all() for v in stats.values())
