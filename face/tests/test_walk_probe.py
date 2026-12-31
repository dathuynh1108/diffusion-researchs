"""Cross-check frozen graph probes with the actual training objective."""

import pytest
import torch
import torch.nn.functional as F

from face.experiments import resolve
from face.graph import log_affinity, teacher_transition, transition
from face.long_study import config, trial
from face.losses import auxiliary
from face.studies.walk_probe import gallery_targets, neighborhoods, probe, walk_terms


def fixture():
    rng = torch.Generator().manual_seed(371)
    z = torch.randn(20, 12, dtype=torch.double, generator=rng).requires_grad_()
    return z, torch.arange(4).repeat_interleave(5)


def test_objective_directions_match_trainer(tmp_path):
    z, y = fixture()
    cfg = config(tmp_path)
    losses, _ = walk_terms(z, y)
    for name in ("A1", "A2", "A3", "A5v2", "A7"):
        recipe = trial if name in {"A3", "A5v2", "A7"} else resolve
        reference, _ = auxiliary(z, y, recipe(cfg, name, 42)["graph"])
        loss = losses["a3"] + losses["extra"] if name == "A5v2" else losses[name.lower()]
        actual = torch.autograd.grad(loss, z, retain_graph=True)[0]
        torch.testing.assert_close(
            actual, torch.autograd.grad(reference, z)[0], rtol=1e-9, atol=1e-12
        )


def test_killed_walk_and_conditional_kl():
    z, y = fixture()
    _, stats = walk_terms(z, y)
    same = y[:, None] == y[None, :]
    kernel = log_affinity(z, 0.25)
    p = transition(kernel)
    q = p * same
    t = teacher_transition(kernel, same)
    torch.testing.assert_close(t, F.normalize(q, p=1))
    torch.testing.assert_close(stats["survive4"], torch.linalg.matrix_power(q, 4).sum(1))
    assert (stats["end4"] > stats["survive4"]).all()
    assert (stats["kl4"] >= stats["self_kl4"]).all()
    assert (stats["survival_kl4"] > 0).all()

    # Equal survival probabilities across each identity remove all within-class
    # path reweighting even when leaving and returning remains possible.
    _, uniform = walk_terms(torch.eye(len(y), dtype=torch.double), y)
    assert uniform["survival_kl4"].abs().max() < 1e-12
    assert uniform["kl4"].min() > 0


def test_peer_is_detached_and_matches_known_controls():
    z, y = fixture()
    peer = z.detach().clone().requires_grad_()
    losses, _ = walk_terms(z, y, peer)
    torch.testing.assert_close(losses["peer"], losses["extra"], atol=1e-12, rtol=1e-10)
    (peer_grad,) = torch.autograd.grad(losses["peer"], peer, allow_unused=True)
    assert peer_grad is None
    losses, _ = walk_terms(z, y, torch.eye(len(y), dtype=torch.double))
    torch.testing.assert_close(losses["peer"], losses["peer_reassigned"])
    torch.testing.assert_close(losses["peer"], losses["peer_uniform"])


def test_neighborhood_and_gallery_are_separate():
    rng = torch.Generator().manual_seed(7)
    raw = torch.randn(11, 8, 20, generator=rng)
    anchors = torch.tensor([0, 3, 6])
    weights = torch.randn(11, 20, generator=rng)
    choices = dict(neighborhoods(weights, anchors, rng, p=4))
    for ids in choices.values():
        assert torch.equal(ids[:, 0], anchors)
        assert all(row.unique().numel() == 4 for row in ids)
    w = F.normalize(weights.double())
    assert torch.equal(choices["nearest"], (w[anchors] @ w.T).topk(4, 1).indices)

    pos, neg, closest = gallery_targets(raw, anchors, k=4)
    gallery = F.normalize(raw[:, 4:].double(), dim=-1)
    q = F.normalize(raw[0, :4].double())
    assert (closest != anchors[:, None]).all()
    torch.testing.assert_close((q * pos[0]).sum(1), (q @ gallery[0].T).min(1).values)
    torch.testing.assert_close((q * neg[0]).sum(1), (q @ gallery[1:].flatten(0, 1).T).max(1).values)
    row = probe(raw, choices["nearest"][0], pos[0], neg[0], closest[0])
    assert 0 <= row["nearest_id_hit"] <= 1
    assert -1 <= row["a7_margin"] <= 1
    with pytest.raises(ValueError):
        gallery_targets(raw, anchors, k=3)
