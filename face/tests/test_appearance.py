"""Controls for the within-person render-block diagnostic."""

import numpy as np
import pytest
import torch
import torch.nn.functional as F

from face.graph import log_affinity, powers, teacher_transition
from face.studies.appearance import measure


def test_orthogonal_views_give_exact_label_null():
    blocks = torch.tensor([[0, 0, 0, 1, 1, 1, 2, 2, 3, 3]])
    out = measure(torch.eye(10)[None], blocks)
    assert out["adjusted"][0] == pytest.approx(0)
    assert out["eta_squared"][0] == pytest.approx(1 / 3)
    assert out["gap"][0] == 0
    for k in ("uniform", "degree", "a7", "one_hop"):
        assert out[k][0] == pytest.approx(8 / 45)


def test_block_constant_vectors_and_mixed_order():
    blocks = torch.tensor([[3, 0, 0, 2, 1, 2, 3, 0, 1, 1]])
    z = F.one_hot(blocks, 4).float()
    out = measure(z, blocks)
    for k in ("adjusted", "gap", "same_nearest"):
        assert out[k][0] == pytest.approx(1)
    assert out["a7"][0] > out["uniform"][0]
    with pytest.raises(ValueError):
        measure(z, blocks * 0)


def test_exhaustive_subsets_agree_with_production_walk():
    import itertools

    blocks = torch.tensor([[0, 2, 1, 1, 3, 0, 3, 1, 0, 2]])
    z = torch.randn(1, 10, 5, dtype=torch.double, generator=torch.Generator().manual_seed(22))
    out = measure(z, blocks)
    rows = []
    for subset in itertools.combinations(range(10), 8):
        y = blocks[0, list(subset)]
        scores = log_affinity(z[0, list(subset)], 0.25)
        t = teacher_transition(scores, torch.ones_like(scores, dtype=torch.bool))
        d = powers(t, [2, 3, 4])
        mask = y[:, None] == y[None, :]
        for mat in d.values():
            rows.append(
                (F.normalize(mat.clone().fill_diagonal_(0), p=1) * mask).sum(1).mean().item()
            )
    assert out["a7"][0] == pytest.approx(np.mean(rows))
