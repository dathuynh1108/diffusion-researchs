"""Independent checks of detached teachers for the pilot's A6 and A7 settings."""

import torch
import torch.nn.functional as F

from face.losses import auxiliary


def test_one_hop_soft_mask_rescales_each_mass_gradient():
    z = torch.randn(
        16,
        12,
        generator=torch.Generator().manual_seed(2027),
        dtype=torch.double,
        requires_grad=True,
    )
    y = torch.arange(2).repeat_interleave(8)
    gamma = 0.02
    actual, _ = auxiliary(z, y, {"mode": "align", "epsilon": 0.25, "steps": [1], "gamma": gamma})
    unit = F.normalize(z)
    p = (8 * (unit @ unit.T)).fill_diagonal_(-torch.inf).softmax(1)
    m = (p * (y[:, None] == y)).sum(1)
    scale = (m * (1 - gamma) / (m + gamma * (1 - m))).detach()
    reference = -(scale * m.log()).mean()
    torch.testing.assert_close(torch.autograd.grad(actual, z), torch.autograd.grad(reference, z))


def test_direct_teacher_cycle_imbalance_does_not_affect_symmetric_logit_gradient():
    # Two identities in orthogonal subspaces. Both have the same within-ID graph.
    angles = torch.deg2rad(torch.tensor([0, 10, 15, 48, 50, 51, 108, 112], dtype=torch.double))
    x = torch.stack([angles.cos(), angles.sin()], dim=1)
    z = torch.block_diag(x, x).requires_grad_()
    y = torch.arange(2).repeat_interleave(8)
    actual, _ = auxiliary(z, y, {"mode": "direct", "epsilon": 0.25, "steps": [2, 3, 4]})

    t = (8 * (x @ x.T)).fill_diagonal_(-torch.inf).softmax(1)
    d = sum(F.normalize(t.matrix_power(k).fill_diagonal_(0), p=1) / 3 for k in (2, 3, 4))
    # A reversible target would have equal products around a cycle in either direction.
    assert d[0, 7] * d[7, 5] * d[5, 0] > 1.1 * d[0, 5] * d[5, 7] * d[7, 0]

    # Find a reversible target with the very same unordered edge totals.
    b = d + d.T
    pi = torch.ones(8, dtype=torch.double) / 8
    for _ in range(500):
        r = b * pi[None, :] / (pi[:, None] + pi[None, :])
        if (r.sum(1) - 1).abs().max() < 1e-13:
            break
        pi = F.normalize(pi * r.sum(1), p=1, dim=0)
    torch.testing.assert_close(r.sum(1), torch.ones_like(pi), atol=1e-12, rtol=0)
    torch.testing.assert_close(pi[:, None] * r, pi[None, :] * r.T)
    torch.testing.assert_close(r + r.T, b)

    unit = F.normalize(z)
    logits = (8 * (unit @ unit.T)).fill_diagonal_(-torch.inf)
    log_p = logits.log_softmax(1).masked_fill(torch.eye(len(z), dtype=torch.bool), 0)
    reference = -(torch.block_diag(r, r) * log_p).sum(1).mean()
    torch.testing.assert_close(torch.autograd.grad(actual, z), torch.autograd.grad(reference, z))
