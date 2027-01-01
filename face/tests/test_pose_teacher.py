"""CPU-only synthetic checks for the A7 pose decomposition."""

from collections import Counter
from itertools import combinations

import numpy as np
import pytest
import torch

from face import graph, losses
from face.studies import pose_teacher as teacher


def test_balanced_slots_and_pair_cooccurrence():
    blocks = list(teacher._subsets())
    assert len(blocks) == 15 and all(
        len(x) == 8 and x[4:] == [10, 11, 12, 13] for x in blocks
    )
    assert Counter(i for x in blocks for i in x[:4]) == dict.fromkeys(range(10), 6)
    counts = Counter(pair for x in blocks for pair in combinations(x[:4], 2))
    assert counts == dict.fromkeys(combinations(range(10), 2), 2)


def test_matches_actual_a7_loss_gradient_and_per_depth_conditioning():
    cfg = teacher._config()
    z = torch.tensor(
        np.random.default_rng(206).normal(size=(4, 8, 16)), requires_grad=True
    )
    p, rho, q = teacher._walk(z, cfg)
    labels = torch.arange(4).repeat_interleave(8)
    same = labels[:, None] == labels[None, :]
    filtered = p * same
    torch.testing.assert_close(rho, filtered / filtered.sum(1, keepdim=True))
    off = ~torch.eye(len(labels), dtype=torch.bool)
    walks = [torch.linalg.matrix_power(rho, t) * off for t in (2, 3, 4)]
    expected = sum(w / w.sum(1, keepdim=True) for w in walks) / 3
    torch.testing.assert_close(q, expected)
    assert not torch.allclose(q, sum(walks) / sum(walks).sum(1, keepdim=True))
    raw = z.reshape(32, 16)
    loss, _ = losses.auxiliary(raw, labels, cfg)
    (actual,) = torch.autograd.grad(loss, z)
    logits = graph.log_affinity(raw, cfg["epsilon"]).masked_fill(~off, 0)
    (predicted,) = torch.autograd.grad(((p - q).detach() * logits).sum() / len(raw), z)
    torch.testing.assert_close(predicted, actual, atol=1e-13, rtol=1e-11)


@pytest.mark.parametrize("frontal", [4, 10])
def test_mass_decomposition_and_role_weighting(frontal):
    k = frontal + 4
    z = torch.tensor(np.random.default_rng(207).normal(size=(16, k, 12)))
    stats = teacher._batch(z, frontal, teacher._config())
    for role, u in (
        ("frontal", 4 / (k - 1)),
        ("profile", frontal / (k - 1)),
        ("all", 8 * frontal / (k * (k - 1))),
    ):
        np.testing.assert_allclose(stats[role, "uniform_cross"], u)
        np.testing.assert_allclose(
            stats[role, "p_minus_q_cross"],
            stats[role, "p_minus_rho_cross"] - stats[role, "q_minus_rho"],
            atol=1e-14,
        )
        np.testing.assert_allclose(
            stats[role, "p_minus_q_cross"] + stats[role, "p_minus_q_within_view"],
            stats[role, "p_true"] - 1,
            atol=1e-14,
        )
        assert (
            stats[role, "p_lt_q_edge_share"] >= stats[role, "rho_lt_q_edge_share"]
        ).all()
    np.testing.assert_allclose(
        stats["all", "q_cross"],
        (frontal * stats["frontal", "q_cross"] + 4 * stats["profile", "q_cross"]) / k,
    )


def test_partial_batch_retains_every_owner_once_and_same_condition_mass():
    x = np.ones((19, 14, 6))
    stats = teacher._owners(x, [list(range(14))], teacher._config())
    np.testing.assert_allclose(stats["all", "p_true"], 13 / (16 * 14 - 1))
    np.testing.assert_allclose(stats["all", "q_minus_uniform"], 0, atol=1e-14)
    np.testing.assert_allclose(stats["all", "q_minus_rho"], 0, atol=1e-14)
    assert stats["all", "p_cross"].shape == (19,)
    with pytest.raises(ValueError, match="at least 16"):
        teacher._owners(x[:15], [list(range(14))], teacher._config())


def test_other_owners_change_only_unconditional_terms():
    z = torch.tensor(np.random.default_rng(208).normal(size=(16, 8, 16)))
    cfg = teacher._config()
    before = teacher._batch(z, 4, cfg)
    z[1:] = z[:1].clone()
    after = teacher._batch(z, 4, cfg)
    for key in ("rho_cross", "q_cross", "uniform_cross"):
        assert before["all", key][0] == pytest.approx(after["all", key][0])
    assert after["all", "p_cross"][0] < before["all", "p_cross"][0]
