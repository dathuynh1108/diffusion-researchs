"""Reference checks on tiny synthetic batches, independent of the face encoder."""

import math

import pytest
import torch
import torch.nn.functional as F

from face.experiments import scales
from face.graph import first_exit, log_affinity, powers, teacher_transition, transition
from face.losses import MODES, auxiliary, row_kl


@pytest.fixture
def batch():
    generator = torch.Generator().manual_seed(31)
    z = torch.randn(8, 5, generator=generator, dtype=torch.float64, requires_grad=True)
    return z, torch.arange(2).repeat_interleave(4)


def test_direct_teacher_reduces_to_supcon_for_uniform_positive_geometry():
    # All A7 off-diagonal targets are uniform here. Matching gradients do
    # not imply matching scalar losses because of target entropy.
    y = torch.arange(3).repeat_interleave(4)
    z = torch.eye(12, dtype=torch.float64, requires_grad=True)
    common = {"epsilon": 0.25, "steps": [2, 3, 4]}
    direct, _ = auxiliary(z, y, {**common, "mode": "direct"})
    supcon, _ = auxiliary(z, y, {**common, "mode": "supcon"})
    assert float((supcon - direct).detach()) == pytest.approx(math.log(3))
    g1 = torch.autograd.grad(direct, z)[0]
    g2 = torch.autograd.grad(supcon, z)[0]
    torch.testing.assert_close(g1, g2, rtol=1e-10, atol=1e-12)


def test_conditional_term_vanishes_with_constant_retention_and_no_returns():
    # Same-ID transition weights need not be uniform. Loss of mass to an
    # absorbing outside state scales the whole block by a constant.
    teacher = torch.tensor([[0, 0.2, 0.8], [0.4, 0, 0.6], [0.7, 0.3, 0]], dtype=torch.float64)
    student = torch.zeros(4, 4, dtype=torch.float64)
    student[:3, :3] = 0.9 * teacher
    student[:3, 3] = 0.1
    student[3, 3] = 1
    for step in range(1, 5):
        target = torch.linalg.matrix_power(teacher, step)
        block = torch.linalg.matrix_power(student, step)[:3, :3]
        conditional = block / block.sum(1, keepdim=True)
        torch.testing.assert_close(conditional, target)
        torch.testing.assert_close(row_kl(block, target), -block.sum(1).log())


@pytest.mark.parametrize("alpha", [0.0, 0.5, 1.0])
@pytest.mark.parametrize("self_loops,lazy", [(False, False), (True, False), (False, True)])
def test_reference_degrees_and_teacher_mask(batch, alpha, self_loops, lazy):
    z, labels = batch
    same = labels[:, None] == labels[None, :]
    log_k = log_affinity(z, 0.5, self_loops=self_loops)
    k = log_k.exp()
    torch.testing.assert_close(k, k.T)
    assert (k.diagonal() > 0).all().item() == self_loops
    px = transition(log_k, alpha=alpha, lazy=lazy)
    for gamma in (0.0, 0.02, 1.0):
        py = teacher_transition(log_k, same, gamma=gamma, alpha=alpha, lazy=lazy)
        assert px.requires_grad and not py.requires_grad
        guided = torch.where(same, k, k * gamma)
        q = guided.sum(-1).pow(alpha)
        a = guided / (q[:, None] * q[None, :])
        expected = a / a.sum(-1, keepdim=True)
        if lazy:
            expected = (expected + torch.eye(len(z))) / 2
        torch.testing.assert_close(py, expected)
        torch.testing.assert_close(py.sum(-1), torch.ones_like(q))
        assert (py >= 0).all()
        if gamma == 0:
            for t, walk in powers(py, [1, 2, 3, 4, 5, 8]).items():
                assert (walk[~same] == 0).all()
                torch.testing.assert_close(walk, torch.linalg.matrix_power(py, t))
        elif gamma == 1:
            torch.testing.assert_close(py, px)


def test_one_hop_identity_value_and_gradient(batch):
    z, y = batch
    kl, _ = auxiliary(z, y, {"mode": "align", "steps": [1]})
    nll, _ = auxiliary(z, y, {"mode": "mass", "steps": [1]})
    torch.testing.assert_close(kl, nll)
    torch.testing.assert_close(torch.autograd.grad(kl, z)[0], torch.autograd.grad(nll, z)[0])


def test_identical_teacher_gives_zero_alignment_and_gradient(batch):
    z, y = batch
    loss, _ = auxiliary(z, y, {"mode": "align", "gamma": 1.0, "alpha": 0.5})
    assert abs(loss.item()) < 1e-12
    assert torch.autograd.grad(loss, z)[0].abs().max() < 1e-12


def test_frozen_target_gradcheck(batch):
    z, y = batch
    # Never recompute the stop-gradient target inside a finite difference.
    target = teacher_transition(log_affinity(z, 0.5), y[:, None] == y, gamma=0.1)
    two_hop = target @ target

    def objective(features):
        p = transition(log_affinity(features, 0.5))
        return row_kl(p @ p, two_hop).mean()

    assert torch.autograd.gradcheck(objective, (z,), fast_mode=True)


def test_supcon_and_uniform_walk_are_distinct_controls(batch):
    z, y = batch
    unit = F.normalize(z, dim=-1)
    scores = (unit @ unit.T) / 0.25
    scores = scores.masked_fill(torch.eye(len(z), dtype=torch.bool), -torch.inf)
    same = y[:, None] == y
    positive = same & scores.isfinite()
    supcon, _ = auxiliary(z, y, {"mode": "supcon", "epsilon": 0.5})
    torch.testing.assert_close(supcon, -scores.log_softmax(-1)[positive].mean())
    p = scores.softmax(-1)
    u = positive.to(z.dtype) / 3
    uniform, _ = auxiliary(z, y, {"mode": "uniform", "epsilon": 0.5, "steps": [2]})
    torch.testing.assert_close(uniform, row_kl(p @ p, u @ u).mean())


def test_multi_scale_conditional_kl_decomposition(batch):
    z, y = batch
    cfg = {"steps": [1, 3], "weights": [0.2, 0.8]}
    kl, stats = auxiliary(z, y, dict(mode="align", **cfg))
    mass, _ = auxiliary(z, y, dict(mode="mass", **cfg))
    assert stats["t1/conditional_kl"].abs() < 1e-12
    torch.testing.assert_close(kl - mass, 0.8 * stats["t3/conditional_kl"])


def test_direct_renormalizes_teacher_and_matches_one_hop(batch):
    z, y = batch
    log_k = log_affinity(z, 0.5)
    p = transition(log_k)
    teacher = teacher_transition(log_k, y[:, None] == y)
    target = (teacher @ teacher).fill_diagonal_(0)
    target = target / target.sum(-1, keepdim=True)
    loss, _ = auxiliary(z, y, {"mode": "direct", "steps": [2], "epsilon": 0.5})
    torch.testing.assert_close(loss, row_kl(p, target).mean())


def test_direct_skips_pure_returns_and_singletons(batch):
    z, _ = batch
    y = torch.tensor([0, 0, 1, 1, 2, 2, 3, 4])
    loss, stats = auxiliary(z, y, {"mode": "direct", "steps": [2]})
    assert stats["t2/invalid_anchors"] == len(z)
    assert stats["no_valid_batch"] == 1
    assert loss == 0 and torch.autograd.grad(loss, z)[0].abs().max() == 0
    _, stats = auxiliary(z, y, {"mode": "direct", "steps": [2, 3]})
    assert stats["t3/valid_anchors"] == stats["valid_anchors"] == 6


def test_endpoint_and_first_exit_on_two_state_chain():
    a = 0.3
    p = torch.tensor([[1 - a, a], [a, 1 - a]], dtype=torch.float64)
    steps = [1, 2, 5]
    exits = first_exit(p, torch.eye(2, dtype=torch.bool), steps)
    for t, s in powers(p, steps).items():
        assert exits[t][0].item() == pytest.approx(1 - (1 - a) ** t)
        assert s[0, 1].item() == pytest.approx((1 - (1 - 2 * a) ** t) / 2)
        assert s[0, 1] <= exits[t][0] + 1e-12


def test_fragmented_identity_can_have_near_zero_alignment():
    # 16x4 faces. Each face shares cosine .7 with one partner, 0 with all
    # other nodes, including the other two faces with the same label.
    z = math.sqrt(0.3) * torch.eye(64, 512, dtype=torch.float64)
    z[torch.arange(64), 64 + torch.arange(64) // 2] = math.sqrt(0.7)
    y = torch.arange(16).repeat_interleave(4)
    loss, stats = auxiliary(z, y, {"mode": "align", "epsilon": 0.1, "steps": [1, 2, 4]})
    assert loss.item() == pytest.approx(0.00011641062, abs=1e-9)
    assert stats["t4/self_mass"] > 0.999
    assert stats["t4/nonself_positive"] < 1e-4


@pytest.mark.parametrize("mode", sorted(MODES))
def test_permutation_relabeling_and_gradient(batch, mode):
    z, y = batch
    steps = [2, 3] if mode == "residual" else [1, 2, 3]
    cfg = {"mode": mode, "steps": steps, "epsilon": 0.5}
    perm = torch.tensor([3, 7, 1, 2, 0, 4, 6, 5])
    loss, stats = auxiliary(z, y, cfg)
    permuted, _ = auxiliary(z[perm], 9 - y[perm], cfg)
    torch.testing.assert_close(loss, permuted)
    assert all(value.ndim == 0 and not value.requires_grad for value in stats.values())
    grad = torch.autograd.grad(loss, z)[0]
    assert torch.isfinite(grad).all() and grad.norm() > 0


@pytest.mark.parametrize("labels", [[1], [1, 2, 3], [1, 1, 1], [1, 1, 2]])
def test_degenerate_batches_under_autocast(labels):
    z = torch.ones(len(labels), 5, dtype=torch.bfloat16, requires_grad=True)
    with torch.autocast("cpu", dtype=torch.bfloat16):
        loss, stats = auxiliary(z, torch.tensor(labels), {"mode": "align", "epsilon": 1e-5})
    assert loss.dtype == torch.float32 and torch.isfinite(loss)
    assert stats["invalid_anchors"] == sum(labels.count(label) == 1 for label in labels)
    assert torch.isfinite(torch.autograd.grad(loss, z)[0]).all()


@pytest.mark.parametrize("steps,weights", [([], None), ([0], None), ([1, 2], [1]), ([1], [-1])])
def test_reject_invalid_scales(steps, weights):
    with pytest.raises(ValueError):
        scales({"steps": steps, "weights": weights})
