import math

import numpy as np
import pytest
import torch
from torch.nn import functional as F

from face.models import ArcFaceHead
from face.studies import margin_geometry as mg


def test_random_walk_requires_bridge_and_excludes_return():
    c = np.random.default_rng(4).normal(size=(10, 7))
    _, p, _ = mg.geometry(c)
    np.testing.assert_allclose(p.sum(1), 1)
    assert np.all(p.diagonal() == 0)
    q = p @ p
    assert q[2, 4] == pytest.approx(
        sum(p[2, k] * p[k, 4] for k in range(10) if k not in (2, 4))
    )
    a = mg.ranked(q)
    np.fill_diagonal(q, 100.0)
    np.testing.assert_array_equal(a, mg.ranked(q))


def test_same_rival_margins_per_row_and_direction():
    c = np.random.default_rng(42).normal(size=(21, 10))
    table = mg.tables(c)
    mask = ~np.eye(len(c), dtype=bool)
    assert tuple(table) == mg.METHODS
    for method in ("direct", "two", "reverse", "degree", "shuffle"):
        margins = table[method][mask].reshape(21, 20)
        np.testing.assert_allclose(
            np.sort(margins), np.broadcast_to(np.linspace(0.4, 0.6, 20), margins.shape)
        )
    np.testing.assert_allclose(table["two"] + table["reverse"], 1.0)
    assert not np.allclose(table["two"], table["shuffle"])
    assert not np.allclose(table["two"], table["direct"])
    np.testing.assert_array_equal(mg.ranked(np.ones((6, 6))), np.zeros((6, 6)))


@pytest.mark.parametrize("m", [0.4, 0.5, 0.6])
def test_constant_reduces_to_native_arcface_for_loss_and_gradient(m):
    torch.manual_seed(7)
    head = ArcFaceHead(11, 7, m, 64)
    y = torch.arange(30) % 7
    x = torch.randn(30, 11)
    x[0] = -head.weight[0].detach()
    x.requires_grad_()
    ref = F.cross_entropy(head(x, y), y)
    c = F.normalize(x) @ F.normalize(head.weight).T
    result = mg.loss(c, y, torch.full((7, 7), m))
    torch.testing.assert_close(ref, result, rtol=2e-6, atol=1e-5)
    for a, b in zip(
        torch.autograd.grad(ref, (x, head.weight)),
        torch.autograd.grad(result, (x, head.weight)),
        strict=True,
    ):
        torch.testing.assert_close(a, b, rtol=1e-4, atol=3e-6)


def test_exact_pair_angles_and_stop_gradient():
    x = torch.tensor([[0.6, 0.1, 0.1]], requires_grad=True, dtype=torch.float64)
    y = torch.tensor([0])
    m = torch.tensor(
        [[0.5, 0.4, 0.6], [0.4, 0.5, 0.6], [0.6, 0.4, 0.5]],
        requires_grad=True,
        dtype=torch.float64,
    )
    logits = mg.relative_logits(x, y, m)
    expected = [0] + [
        64 * (0.1 - math.cos(math.acos(0.6) + angle)) for angle in (0.4, 0.6)
    ]
    np.testing.assert_allclose(logits.detach().numpy(), [expected])
    mg.loss(x, y, m).backward()
    assert m.grad is None
    assert x.grad[0, 2] > x.grad[0, 1] > 0
    assert x.grad[0, 0] < 0


def test_reject_degenerate_graph():
    with pytest.raises(ValueError):
        mg.tables(np.eye(2))
    with pytest.raises(ValueError):
        mg.tables(np.zeros((5, 4)))
    with pytest.raises(ValueError):
        mg.relative_logits(torch.eye(3), torch.arange(3), torch.eye(2))


@pytest.mark.parametrize("t", [1, 2])
def test_diffusion_distance_is_stationary_weighted(t):
    c = np.random.default_rng(82).normal(size=(15, 8))
    _, p, d = mg.geometry(c)
    pi = d / d.sum()
    np.testing.assert_allclose(pi @ p, pi)
    walk = np.linalg.matrix_power(p, t)
    d2, r = mg.distance_stats(walk, pi)
    ref = (((walk[:, None] - walk[None, :]) ** 2) / pi).sum(2)
    np.testing.assert_allclose(d2, ref, atol=1e-11)
    np.testing.assert_allclose(r, (walk**2 / pi).sum(1))
    np.testing.assert_allclose(
        d2,
        r[:, None] + r[None, :] - 2 * np.linalg.matrix_power(p, 2 * t) / pi,
        atol=1e-10,
    )
    tables = mg.controls(c)
    np.testing.assert_allclose(tables[f"near{t}"] + tables[f"far{t}"], 1)
    assert np.isfinite(d2).all()


def test_conditional_shuffle_preserves_joint_strata():
    rng = np.random.default_rng(1)
    size = 131
    scores = rng.normal(size=(size, size))
    direct = mg.ranked(scores)
    density = mg.ranked(np.broadcast_to(scores[0], scores.shape))
    vals = rng.normal(size=scores.shape)
    res = mg.conditional_shuffle(vals, direct, density)
    np.testing.assert_array_equal(res.diagonal(), vals.diagonal())
    assert not np.array_equal(res, vals)
    for i in range(size):
        changed = np.argsort(res[i])
        before = np.argsort(vals[i])
        for ranks, borders in (
            (direct, [-0.8, -0.6, -0.4, -0.2, 0, 0.2, 0.4, 0.6, 0.8, 0.9, 0.98]),
            (density, [-0.8, -0.6, -0.4, -0.2, 0, 0.2, 0.4, 0.6, 0.8]),
        ):
            np.testing.assert_array_equal(
                np.digitize(ranks[i][changed], borders),
                np.digitize(ranks[i][before], borders),
            )
        np.testing.assert_array_equal(res[i][changed], vals[i][before])
