"""CPU checks of the one-step spatial pilot using generated data only."""

from types import SimpleNamespace

import numpy as np
import pytest
import torch
from torch import nn
from torch.nn.functional import normalize

from face.artifacts import Embedding
from face.studies import metric_encode
from face.studies import quality_spatial as spatial


def test_graph_gradient_matches_autograd_on_active_pairs():
    rng = np.random.default_rng(230)
    raw = spatial._unit(rng.normal(size=(12, 8, 7)))
    center, matrix = rng.normal(size=7), rng.normal(size=(7, 7))
    dq, _, _, stats = spatial._direction(raw, center, matrix)
    x = torch.tensor(raw, requires_grad=True)
    z = normalize((x - torch.tensor(center)) @ torch.tensor(matrix), dim=-1).flatten(
        0, 1
    )
    i, j = torch.triu_indices(len(z), len(z), 1)
    same = i // 8 == j // 8
    scores = (z[i] * z[j]).sum(1)
    p = scores[same].topk(stats["positive_pairs"], largest=False).values
    n = scores[~same].topk(stats["negative_pairs"]).values
    objective = p.mean() - n.mean()
    objective.backward()
    assert objective.item() == pytest.approx(stats["objective"])
    np.testing.assert_allclose(dq, x.grad.numpy().reshape(dq.shape), atol=1e-12)


def _tiny():
    output = nn.BatchNorm1d(512)
    output.weight.requires_grad_(False)
    return Embedding(
        nn.Sequential(
            nn.Conv2d(3, 4, 1, stride=16),
            nn.BatchNorm2d(4),
            *(nn.Identity() for _ in range(8)),
            nn.Conv2d(4, 4, 1, bias=False),
            nn.BatchNorm2d(4),
            nn.Flatten(),
            nn.Linear(196, 512),
            output,
        )
    ).eval()


def test_microbatches_sum_one_global_direction_and_check_the_replay(monkeypatch):
    rng = np.random.default_rng(42)
    rgb = rng.integers(256, size=(7, 112, 112, 3), dtype=np.uint8)
    dq = rng.normal(size=(7, 512)).astype(np.float32)
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(42)
        model = _tiny()
    prefix, tail = model.encoder[:10], model.encoder[10:]
    raw = model((torch.from_numpy(rgb).permute(0, 3, 1, 2).float() - 127.5) / 127.5)
    expected = torch.autograd.grad(raw, tail[3].weight, torch.from_numpy(dq))[0]
    monkeypatch.setattr(spatial, "BATCH", 3)
    cached = raw.detach().numpy()
    spatial._accumulate(prefix, tail, rgb, cached, dq, "cpu")
    torch.testing.assert_close(tail[3].weight.grad, expected)
    with pytest.raises(ValueError, match="replay"):
        spatial._accumulate(prefix, tail, rgb, cached[::-1], dq, "cpu")


def test_one_global_step_preserves_prefix_eval_and_bn_statistics(monkeypatch):
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(32)
        model = _tiny()
    before = {k: x.clone() for k, x in model.state_dict().items()}
    rng = np.random.default_rng(9)
    images = rng.integers(256, size=(10, 8, 112, 112, 3), dtype=np.uint8)
    with torch.inference_mode():
        vectors = metric_encode._encode(model, images, "cpu")
    graph = SimpleNamespace(matrix=np.eye(512), offset=np.zeros(512))
    monkeypatch.setattr(spatial, "BATCH", 12)
    monkeypatch.setattr(spatial, "PROBE", 48)
    rows, audit = spatial._pilot(
        model, images[:8], vectors[:8], images[8:], vectors[8:], graph, "cpu"
    )
    assert [r["method"] for r in rows] == ["graph", "head", "spatial"]
    assert audit["replay_max_l2"] < 1e-5
    assert audit["spatial_rms"] == pytest.approx(0.03, abs=1e-3)
    assert not any(m.training for m in model.modules())
    assert not model.encoder[14].weight.requires_grad
    changed = {
        k for k, t in model.state_dict().items() if not torch.equal(t, before[k])
    }
    assert changed == {
        "encoder.10.weight",
        "encoder.11.weight",
        "encoder.11.bias",
        "encoder.13.weight",
        "encoder.13.bias",
        "encoder.14.bias",
    }


def test_scores_match_exhaustive_negative_ranks():
    z = spatial._unit(np.random.default_rng(9).normal(size=(24, 8, 9)))
    flat = z.reshape(-1, 9)
    i, j = np.triu_indices(len(flat), 1)
    values = (flat @ flat.T)[i, j]
    same = i // 8 == j // 8
    pos, neg = values[same], values[~same]
    rank = (neg[:, None] >= pos[None, :]).mean(0)
    expected = -100 * np.log10(np.clip(1000 * rank, 0.1, 1)).mean()
    scores = spatial._scores(z)
    assert scores["log_tar_pct"] == pytest.approx(expected)
    assert scores["tar_1e3_pct"] == pytest.approx(100 * (rank <= 1e-3).mean())


def test_does_not_replace_an_existing_report(tmp_path):
    with pytest.raises(FileExistsError):
        spatial.run(tmp_path, tmp_path, tmp_path, "cpu")
