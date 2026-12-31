"""Exact disjoint views and held-out mass for the pilot mechanism diagnostic."""

import pytest
import torch
import torch.nn.functional as F

from face.losses import auxiliary
from face.studies.positive_coverage import audit, draws, select


def test_balance_and_no_visibility_of_the_omitted_pair():
    ids, kept, omitted = draws(20)
    assert all(len(r.unique()) == 16 for r in ids)
    views = torch.cat([kept, omitted], dim=-1).sort().values
    assert torch.equal(views, torch.arange(10).expand_as(views))
    for i in range(20):
        pairs, counts = omitted[ids == i].unique(dim=0, return_counts=True)
        assert len(pairs) == 45 and (counts == 4).all()
    with pytest.raises(ValueError):
        draws(10)


def test_reference_selection_matches_full_batch_training():
    z = torch.randn(2, 16, 8, 11, dtype=torch.double, generator=torch.Generator().manual_seed(37))
    x = F.normalize(z, dim=-1)
    cos = x @ x.transpose(2, 3)
    weights = select(cos)
    for method, mode in (
        ("Cosine", "cosine_residual"),
        ("Degree", "degree_residual"),
        ("Residual", "residual"),
        ("Pooled", "pooled_positive"),
    ):
        for i in range(len(x)):
            measured = ((1 - cos[i]) * weights[method][i]).sum()
            expected, _ = auxiliary(
                z[i].flatten(0, 1),
                torch.arange(16).repeat_interleave(8),
                {"mode": mode, "steps": [2, 3, 4]},
            )
            torch.testing.assert_close(measured, expected)


def test_uniform_matches_every_genuine_pair_once_in_expectation():
    z = torch.randn(20, 10, 7, generator=torch.Generator().manual_seed(17))
    blocks = torch.tensor([[0, 0, 0, 1, 1, 1, 2, 2, 3, 3]]).repeat(20, 1)
    x = F.normalize(z.double(), dim=-1)
    s = x @ x.transpose(1, 2)
    expected = (s[:, ~torch.eye(10, dtype=torch.bool)] < 0.15).double().mean()
    uniform = next(audit(z, blocks, 0.15))
    assert uniform["selector"] == "Uniform"
    assert uniform["omitted_miss_mass"] == pytest.approx(float(expected))
    assert uniform["seen_miss_mass"] == pytest.approx(float(expected))
    assert uniform["effective_ids"] == pytest.approx(16)
    assert uniform["effective_pairs"] == pytest.approx(448)
