"""Independent dense pair selection and autograd checks on synthetic inputs."""

import math

import numpy as np
import pytest
import torch
from numpy.testing import assert_allclose, assert_array_equal
from torch.nn import functional as F

from face.reviews.teacher_study.analysis.compact_head import CompactHead
from face.studies import quality_loss as loss
from face.studies import quality_train


def _unit(x):
    return x / np.linalg.norm(x, axis=-1, keepdims=True)


@pytest.mark.parametrize("pf,nf", [(0.2, 0.001), (1.0, 1.0), (1e-10, 1e-10)])
def test_global_mining_matches_dense_pairs_across_three_blocks(pf, nf):
    z = _unit(np.random.default_rng(98).normal(size=(69, 8, 16)))
    flat = z.reshape(-1, 16)
    i, j = np.triu_indices(len(flat), 1)
    scores = (flat @ flat.T)[i, j]
    pos = i // 8 == j // 8
    genuine, impostor = loss.mine(z, pf, nf)
    for pairs, mask, fraction, sign in (
        (genuine, pos, pf, 1),
        (impostor, ~pos, nf, -1),
    ):
        indices = np.flatnonzero(mask)
        count = max(1, int(fraction * len(indices)))
        expected = indices[np.argsort(sign * scores[mask])[:count]]
        order = np.argsort(sign * pairs.value)
        assert_array_equal(pairs.left[order], i[expected])
        assert_array_equal(pairs.right[order], j[expected])
        assert_allclose(pairs.value[order], scores[expected], atol=1e-14, rtol=0)


def test_ties_keep_exact_budget_of_distinct_unordered_pairs():
    positive, negative = loss.mine(np.ones((40, 8, 1)))
    for pairs, count, same in ((positive, 224, True), (negative, 49, False)):
        assert len(set(zip(pairs.left, pairs.right, strict=True))) == count
        assert len(pairs.value) == count
        assert (pairs.left < pairs.right).all()
        assert ((pairs.left // 8 == pairs.right // 8) == same).all()
        assert (pairs.value == 1).all()


def test_both_spherical_gradients_match_normalized_torch_topk():
    # The all-positive control spans the 4096-pair derivative chunk boundary.
    z = _unit(np.random.default_rng(23).normal(size=(41, 16, 9)))
    x = torch.tensor(z.reshape(-1, 9), requires_grad=True)
    w = torch.eye(9, dtype=x.dtype, requires_grad=True)
    u = F.normalize(x @ w, dim=1)
    i, j = torch.triu_indices(len(x), len(x), offset=1)
    scores = (u @ u.T)[i, j]
    same = i // 16 == j // 16
    pos, neg = scores[same], scores[~same]
    terms = (
        pos.topk(len(pos) // 5, largest=False).values.mean(),
        neg.topk(len(neg) // 1000).values.mean(),
        pos.mean(),
    )
    matrices = (*loss.components(z), *loss.components(z, all_positive=True))
    pairs = (*loss.mine(z), loss.mine(z, pos_fraction=1)[0])
    for term, matrix, sampled in zip(terms, matrices, pairs, strict=True):
        dx, dw = torch.autograd.grad(term, (x, w), retain_graph=True)
        rows = loss.derivative(z, sampled)
        assert_allclose(rows, dx.numpy(), rtol=0, atol=5e-15)
        assert_allclose(matrix, dw.numpy(), rtol=0, atol=5e-15)
        assert_allclose((rows * x.detach().numpy()).sum(1), 0, atol=1e-15)


def test_merge_and_adapt_match_sequential_normalized_step():
    rng = np.random.default_rng(101)
    graph = CompactHead(rng.normal(size=(15, 9)), rng.normal(scale=0.02, size=15))
    photos = _unit(rng.normal(size=(47, 8, 15)))
    other = _unit(rng.normal(size=(31, 15)))
    pos, neg = loss.components(graph.encode(photos))
    residual = loss.update(pos - neg)
    assert_allclose(np.linalg.norm(residual, ord=2), 0.1, rtol=1e-12)
    expected = _unit(graph.encode(other) @ (np.eye(9) + residual))
    matrix = (graph.matrix.astype(float) @ (np.eye(9) + residual)).astype(np.float32)
    for head in (loss.merge(graph, residual), loss.adapt(graph, photos)):
        assert_array_equal(head.offset, graph.offset)
        assert_array_equal(head.matrix, matrix)
        # Fused and sequential float32 projections round at different stages.
        assert_allclose(head.encode(other), expected, atol=1e-6, rtol=0)


def test_three_arc_steps_match_fixed_centers_and_additive_angle(monkeypatch):
    n, d = 7, 11
    monkeypatch.setattr(quality_train, "OWNERS", n)
    monkeypatch.setattr(quality_train, "WIDTH", d)
    rng = np.random.default_rng(3201)
    graph = CompactHead(np.eye(d), np.zeros(d))
    train = _unit(rng.normal(size=(n, 32, d)))
    photo = _unit(rng.normal(size=(n, 8, d)))
    with torch.random.fork_rng(devices=[]):
        residual, history = quality_train._arc(graph, train, photo)
    enrolled = torch.from_numpy(graph.encode(train)).double()
    centers = F.normalize(F.normalize(enrolled, dim=-1).mean(1), dim=-1)
    x = torch.from_numpy(graph.encode(photo)).double().reshape(-1, d)
    labels = torch.arange(n).repeat_interleave(8)
    w = torch.eye(d, dtype=x.dtype)
    expected = []
    for step in range(4):
        w.requires_grad_()
        scores = F.normalize(x @ w, dim=1) @ centers.T
        target = scores[torch.arange(len(labels)), labels]
        assert (target > -math.cos(0.5)).all()
        margin = (target.acos() + 0.5).cos()
        logits = scores.scatter(1, labels[:, None], margin[:, None])
        ce = F.cross_entropy(64 * logits, labels)
        expected.append(ce.item())
        if step < 3:
            (grad,) = torch.autograd.grad(ce, w)
            w = w.detach() - 0.04 * grad / torch.linalg.svdvals(grad).max()
    assert_allclose(history, expected, rtol=2e-6, atol=2e-6)
    assert_allclose(residual, w.detach().numpy() - np.eye(d), rtol=0, atol=2e-6)
    assert 0 < np.linalg.norm(residual, ord=2) <= 0.12 + 1e-6


def test_invalid_fractions_panels_and_updates():
    x = np.ones((2, 3, 1))
    for bad in (0, -0.1, 1.1, np.nan):
        with pytest.raises(ValueError):
            loss.mine(x, pos_fraction=bad)
        with pytest.raises(ValueError):
            loss.mine(x, neg_fraction=bad)
        with pytest.raises(ValueError):
            loss.update(np.eye(2), step=bad)
    for panel in (x[:1], x[:, :1], x * 0.5):
        with pytest.raises(ValueError):
            loss.mine(panel)
    with pytest.raises(ValueError, match="gradient"):
        loss.update(np.zeros((2, 2)))
    with pytest.raises(ValueError, match="step"):
        loss.update(np.eye(2), step=1)
    with pytest.raises(ValueError, match="square"):
        loss.merge(CompactHead(np.eye(3), np.zeros(3)), np.eye(2))
