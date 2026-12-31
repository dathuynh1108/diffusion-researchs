"""Tiny CPU references for the single-step transfer diagnostic."""

import math
from copy import deepcopy

import pytest
import torch
import torch.nn.functional as F

from face.models import build_model
from face.studies.transfer_step import step


@pytest.fixture
def batch():
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(331)
        model = build_model({"backbone": "tiny", "dimension": 12, "scale": 64.0}, 8)
        opt = torch.optim.SGD(model.parameters(), lr=0.03, momentum=0.9, weight_decay=5e-4)
        for param in model.parameters():
            if param.requires_grad:
                opt.state[param]["momentum_buffer"] = torch.randn_like(param) * 0.03
        x = torch.randn(32, 3, 24, 24)
        y = torch.arange(8).repeat_interleave(4)
        a = torch.arange(32)
        triples = torch.stack([a, a ^ 1, (a + 4) % 32], dim=1)
    return model, opt, x, y, triples


def flat(model):
    return torch.cat([p.grad.flatten() for p in model.parameters() if p.grad is not None])


def test_a0_matches_full_backward_with_clipping_momentum_and_decay(batch):
    model, opt, x, y, _ = batch
    ref, ref_opt = deepcopy((model, opt))
    _, loss = ref(x, y)
    loss.backward()
    norm = torch.nn.utils.clip_grad_norm_(ref.parameters(), 5.0)
    ref_opt.param_groups[0]["lr"] = 0.017
    ref_opt.step()
    with torch.no_grad(), torch.autocast("cpu", dtype=torch.bfloat16):
        stats = step(model, opt, x, y, None, lr=0.017)
    assert stats["base_norm"] == pytest.approx(float(norm))
    assert stats["aux_norm"] == stats["clipped_delta_norm"] == 0
    assert stats["joint_norm"] > 5
    torch.testing.assert_close(model.state_dict(), ref.state_dict(), atol=0, rtol=0)
    torch.testing.assert_close(opt.state_dict(), ref_opt.state_dict(), atol=0, rtol=0)


def test_selected_triplets_match_full_gradient_reference(batch):
    model, opt, x, y, triples = batch
    ref, ref_opt = deepcopy((model, opt))
    aux_ref = deepcopy(model)
    _, base = ref(x, y)
    base.backward()
    g = flat(ref)
    torch.nn.utils.clip_grad_norm_(ref.parameters(), 5.0)
    clipped_base = flat(ref)

    z = F.normalize(aux_ref.encoder(x), dim=1)
    sim = z @ z.T
    a, p, n = triples.T
    aux = F.softplus(8 * (sim[a, n] - sim[a, p])).mean()
    aux.backward()
    assert aux_ref.head.weight.grad is None
    h = torch.cat([flat(aux_ref), torch.zeros_like(ref.head.weight.grad.flatten())])
    scale = 0.13 * g.norm() / h.norm()
    joint = g + scale * h
    torch.nn.utils.vector_to_parameters(
        joint, [t.grad for t in ref.parameters() if t.grad is not None]
    )
    torch.nn.utils.clip_grad_norm_(ref.parameters(), 5.0)
    delta = (flat(ref) - clipped_base).norm()
    ref_opt.param_groups[0]["lr"] = 0.01
    ref_opt.step()
    stats = step(model, opt, x, y, triples, ratio=0.13)
    assert all(type(v) is float and math.isfinite(v) for v in stats.values())
    assert stats["aux_loss"] == pytest.approx(aux.item())
    assert stats["grad_cosine"] == pytest.approx(float(F.cosine_similarity(g, h, dim=0)), abs=1e-5)
    assert stats["scale"] * stats["aux_norm"] == pytest.approx(0.13 * stats["base_norm"])
    assert stats["clipped_delta_norm"] == pytest.approx(float(delta), abs=1e-5)
    torch.testing.assert_close(model.state_dict(), ref.state_dict(), atol=2e-6, rtol=1e-5)
    torch.testing.assert_close(opt.state_dict(), ref_opt.state_dict(), atol=2e-6, rtol=1e-5)


def test_wrong_triplet_order_is_rejected_before_forward(batch):
    model, opt, x, y, triples = batch
    with pytest.raises(ValueError, match="impostor"):
        step(model, opt, x, y, triples[:, [0, 2, 1]])
    assert model.encoder[1].num_batches_tracked.item() == 0
