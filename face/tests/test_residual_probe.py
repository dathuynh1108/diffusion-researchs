"""Sanity checks for the frozen, post-training probes."""

from pathlib import Path

import pytest
import torch

from face.models import build_model
from face.residual_study import config, variants
from face.studies.residual_probe import batch_probe, gradient_summary, rules


def test_different_identity_weights_even_when_pair_choices_agree():
    # Both methods can select identical pairs yet give the harder identities
    # very different aggregate mass. These are valid eight-vector Gram matrices.
    x = torch.tensor([0] * 4 + [1] * 4)
    same = x[None, :] == x[:, None]
    b = torch.tensor([0.10] * 8 + [0.65] * 8, dtype=torch.double)
    cos = torch.where(same, 0.90, b[:, None, None])
    cos.diagonal(dim1=1, dim2=2).fill_(1)
    assert torch.linalg.eigvalsh(cos).min() > 0
    w = rules(cos)
    for value in w.values():
        assert value.sum() == pytest.approx(1)
        assert value[:, same].sum() == 0
    assert w["Residual"][:8].sum() == pytest.approx(0.0269, abs=5e-5)
    assert w["Cosine"][:8].sum() == pytest.approx(0.5763, abs=5e-5)
    torch.testing.assert_close(w["Residual"], w["Matched"])
    torch.testing.assert_close(w["Degree"], w["Cosine"])


def test_probe_uses_global_clipping():
    g = {"A0": torch.tensor([10.0, 0.0]), "Residual": torch.tensor([0.0, 10.0])}
    g.update({k: torch.tensor([1.0, 0.0]) for k in ("Cosine", "Matched", "Degree")})
    out = gradient_summary(g, 1)
    assert out["Cosine_clip_change"] < 1e-6
    assert out["Residual_clip_change"] == pytest.approx((2 - 2**0.5) ** 0.5)
    assert out["Residual_arc_cos"] == 0
    assert out["Residual_norm_ratio"] == 1


def test_batch_probe_does_not_update_model_parameters():
    plans = variants(config(Path("unused")), 42)
    model = build_model({"backbone": "tiny", "dimension": 8}, 4)
    params = [p.detach().clone() for p in model.parameters()]
    generator = torch.Generator().manual_seed(15)
    images = torch.randn(32, 3, 32, 32, generator=generator)
    labels = torch.arange(4).repeat_interleave(8)
    blocks = torch.arange(4).repeat_interleave(2).repeat(4, 1)
    stats = batch_probe(model, images, labels, blocks, plans)
    assert stats["uniform_across"] == pytest.approx(6 / 7)
    assert stats["Residual_hardest_share"] == pytest.approx(stats["Matched_hardest_share"])
    for old, param in zip(params, model.parameters(), strict=True):
        assert param.grad is None
        torch.testing.assert_close(old, param)
