"""Independent CPU checks of in-batch photo targets and student gradients."""

import pytest
import torch
from torch.nn import functional as F

from face.losses import auxiliary
from face.studies.image_walk import student_loss, targets

VARIANTS = (
    "uniform",
    "move",
    "cut",
    "nb",
    "hard",
    "degree",
    "mix_joint",
    "mix_control",
)


def _batch(k=8):
    rng = torch.Generator().manual_seed(5148)
    return torch.randn(3 * k, 12, generator=rng, requires_grad=True)


def _enumerate(z, temperature):
    # Explicit two-step paths on one owner. Weighted and uniform choices at
    # either hop share the same allowed vertices.
    k = len(z)
    scores = z.double() @ z.double().T / temperature
    probs = scores.fill_diagonal_(-torch.inf).softmax(-1)
    uniform = (1 - torch.eye(k, dtype=torch.float64)) / (k - 1)
    nb, hard, degree = (torch.zeros_like(probs) for _ in range(3))
    for i in range(k):
        for j in range(k):
            if i == j:
                continue
            remaining = [r for r in range(k) if r not in (i, j)]
            step = scores[j, remaining].softmax(-1)
            nb[i, remaining] += probs[i, j] * step
            hard[i, remaining] += probs[i, j] / (k - 2)
            degree[i, remaining] += step / (k - 1)
    move, cut = torch.zeros_like(probs), torch.zeros_like(probs)
    for t in (2, 3, 4):
        walk = torch.linalg.matrix_power(probs, t)
        for i in range(k):
            mass = walk[i, i].clone()
            walk[i, i] = 0
            move[i] += (walk[i] + mass * uniform[i]) / 3
            cut[i] += walk[i] / walk[i].sum() / 3
    return {
        "uniform": uniform,
        "move": move,
        "cut": cut,
        "nb": nb,
        "hard": hard,
        "degree": degree,
        "mix_joint": (nb + uniform) / 2,
        "mix_control": (hard + degree) / 2,
    }


def test_all_targets_match_explicit_paths():
    z = F.normalize(_batch(5), dim=-1)
    expected = [_enumerate(g, 0.19) for g in z.detach().split(5)]
    for variant in VARIANTS:
        q = targets(z, 5, variant, 0.19)
        assert q.shape == (3, 5, 5) and not q.requires_grad
        assert q.dtype == torch.float32
        assert (q >= 0).all() and (q.diagonal(dim1=-2, dim2=-1) == 0).all()
        torch.testing.assert_close(q.sum(-1), torch.ones(3, 5))
        torch.testing.assert_close(
            q, torch.stack([g[variant] for g in expected]).float()
        )


@pytest.mark.parametrize("variant", VARIANTS)
def test_student_matches_full_batch_detached_cross_entropy(variant):
    raw = _batch()
    with torch.autocast("cpu", dtype=torch.bfloat16):
        loss = student_loss(raw, 8, variant)
        q = targets(F.normalize(raw, dim=-1), 8, variant)
    assert loss.dtype == q.dtype == torch.float32
    z = F.normalize(raw, dim=-1)
    scores = (z @ z.T / 0.125).fill_diagonal_(-torch.inf)
    dense = torch.block_diag(*q.unbind())
    logp = scores.log_softmax(-1).masked_fill(torch.eye(len(raw), dtype=torch.bool), 0)
    expected = -(dense * logp).sum(-1).mean()
    torch.testing.assert_close(loss, expected)
    torch.testing.assert_close(
        torch.autograd.grad(loss, raw)[0], torch.autograd.grad(expected, raw)[0]
    )


@pytest.mark.parametrize("variant,mode", [("uniform", "supcon"), ("cut", "direct")])
def test_supcon_and_a7_gradients(variant, mode):
    raw = _batch()
    labels = torch.arange(3).repeat_interleave(8)
    config = {"mode": mode, "epsilon": 0.25, "steps": [2, 3, 4]}
    reference, _ = auxiliary(raw, labels, config)
    loss = student_loss(raw, 8, variant)
    if variant == "uniform":
        torch.testing.assert_close(loss, reference)
    # A7 reports KL at each depth, while this objective reports cross entropy.
    torch.testing.assert_close(
        torch.autograd.grad(loss, raw)[0], torch.autograd.grad(reference, raw)[0]
    )


def test_two_shots_return_fallback_and_three_shot_hard_positive_identity():
    z = F.normalize(_batch(2), dim=-1)
    for method in ("move", "cut"):
        torch.testing.assert_close(targets(z, 2, method), targets(z, 2, "uniform"))
    for method in ("nb", "hard", "degree", "mix_joint", "mix_control"):
        with pytest.raises(ValueError, match="three"):
            targets(z, 2, method)

    z = F.normalize(_batch(3), dim=-1)
    groups = z.view(3, 3, -1)
    scores = -(groups @ groups.transpose(1, 2)) / 0.125
    reverse = scores.masked_fill(torch.eye(3, dtype=torch.bool), -torch.inf).softmax(-1)
    for method in ("nb", "hard"):
        torch.testing.assert_close(targets(z, 3, method), reverse)
    torch.testing.assert_close(targets(z, 3, "mix_joint"), targets(z, 3, "mix_control"))


def test_saturated_return_probabilities_are_safe():
    raw = torch.tensor([[1.0, 0], [1.0, 0], [-1.0, 0], [-1.0, 0]], requires_grad=True)
    for variant in VARIANTS:
        q = targets(raw, 4, variant, temperature=0.001)
        torch.testing.assert_close(q.sum(-1), torch.ones(1, 4))
        value = student_loss(raw, 4, variant, temperature=0.001)
        assert torch.isfinite(value)
        assert torch.isfinite(torch.autograd.grad(value, raw)[0]).all()


def test_invalid_shapes_and_options():
    raw = _batch()
    for f in (targets, student_loss):
        for bad in (raw[:0], raw[:-1], raw[0], raw[:, :0]):
            with pytest.raises(ValueError):
                f(bad, 8, "uniform")
        for k in (0, 1, 8.0):
            with pytest.raises(ValueError):
                f(raw, k, "uniform")
        for temperature in (0, -1, float("nan"), float("inf")):
            with pytest.raises(ValueError):
                f(raw, 8, "uniform", temperature)
        with pytest.raises(ValueError, match="variant"):
            f(raw, 8, "unknown")
