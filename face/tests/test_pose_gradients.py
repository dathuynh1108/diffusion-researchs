"""Independent, synthetic checks of the raw embedding gradient probe."""

import json
import math

import pytest
import torch
from torch.nn import functional as F

from face.models import ArcFaceHead, build_model
from face.studies import pose_gradients as probe


def test_recipe_distinguishes_snn_from_multi_hop(tmp_path):
    recipes = probe.graphs(tmp_path, 43)
    assert recipes["A1"]["mode"] == "supcon"
    assert recipes["A2"]["mode"] == "mass"
    assert recipes["A7"]["mode"] == "direct"
    for method, graph in recipes.items():
        steps = [2, 3, 4] if method == "A7" else [1]
        assert graph["steps"] == steps
        assert graph["weights"] == pytest.approx([1 / len(steps)] * len(steps))
        assert graph["epsilon"] == 0.25
        assert graph["beta"] == 0.05
        assert not any(graph[key] for key in ("alpha", "gamma", "lazy", "self_loops"))


def test_embedding_derivatives_include_both_endpoints_and_original_global_ids(tmp_path):
    generator = torch.Generator().manual_seed(8340)
    z = torch.randn(24, 12, generator=generator)
    labels = torch.tensor([2, 11, 4]).repeat_interleave(8)
    head = ArcFaceHead(12, 15, 0.5, 64).requires_grad_(False)
    head.weight.copy_(torch.randn(15, 12, generator=generator))
    g = probe.gradients(z, labels, head, probe.graphs(tmp_path, 42), 0.05)

    raw = z.clone().requires_grad_(True)
    logits = F.normalize(raw) @ F.normalize(head.weight).T
    idx = torch.arange(len(raw))
    target = torch.cos(logits[idx, labels].acos() + 0.5)
    adjusted = logits.clone()
    adjusted[idx, labels] = target
    ce = F.cross_entropy(64 * adjusted, labels)
    (expected,) = torch.autograd.grad(ce, raw)
    torch.testing.assert_close(g["CE"], expected.double(), atol=1e-6, rtol=1e-5)

    u = F.normalize(z.double())
    eye = torch.eye(len(z), dtype=torch.bool)
    pairs = (labels[:, None] == labels) & ~eye
    log_k = 8 * (u @ u.T)
    student = log_k.masked_fill(eye, -torch.inf).softmax(1)
    same = log_k.masked_fill(~pairs, -torch.inf).softmax(1)
    distributions = []
    for t in (2, 3, 4):
        walk = torch.linalg.matrix_power(same, t).masked_fill(eye, 0)
        distributions.append(walk / walk.sum(1, keepdim=True))
    teacher = torch.stack(distributions).mean(0)

    def projected(diff):
        tangent = (diff + diff.T) @ u
        tangent -= u * (u * tangent).sum(1, keepdim=True)
        return 0.05 * 8 * tangent / len(z) / z.double().norm(dim=1, keepdim=True)

    expected = {
        "A1": projected(student - pairs.double() / 7),
        "A2": projected(student - same),
        "A7": projected(student - teacher),
    }
    for name, value in expected.items():
        torch.testing.assert_close(g[name], value, atol=2e-8, rtol=1e-5)
    torch.testing.assert_close(
        g["A7"] - g["A2"], projected(same - teacher), atol=2e-8, rtol=1e-5
    )
    assert head.weight.grad is None
    assert z.grad is None


def test_conflict_rates_exclude_rows_with_zero_vectors():
    a = torch.tensor([[1, 0], [0, 2], [0, 0], [4, 0]], dtype=torch.float64)
    b = torch.tensor([[-1, 0], [0, 1], [1, 0], [0, 1]], dtype=torch.float64)
    result = probe.compare(a, b)
    assert result["active_images"] == 3
    assert result["image_conflict_fraction"] == pytest.approx(1 / 3)
    assert result["mean_image_cosine"] == 0
    assert result["norm_ratio"] == pytest.approx(math.sqrt(21) / 2)
    assert result["cosine"] == pytest.approx(1 / (2 * math.sqrt(21)))
    assert result["difference_over_right"] == pytest.approx(math.sqrt(23) / 2)
    with pytest.raises(ValueError, match="nonzero"):
        probe.compare(a * 0, b)


def test_fork_must_match_data_and_classifier(monkeypatch, tmp_path):
    root = tmp_path / "seed-44"
    for part in ("prefix", "fork", "A3"):
        (root / part).mkdir(parents=True)
    (root / "prefix/final.pt").write_bytes(b"initial")
    (root / "fork/resume.pt").write_bytes(b"shared")
    train = probe.PILOT_FINGERPRINTS["train"]
    cfg = {"backbone": "tiny", "dimension": 9}
    monkeypatch.setattr(probe.image_fit_data, "OWNERS", 6)
    net = build_model(cfg, 6)
    state = {
        "epoch": 30,
        "history": [{"epoch": t} for t in range(1, 31)],
        "config": {"model": cfg, "train": {"p": 16, "k": 8}},
        "fingerprints": {"train": train},
        "prefix": probe.image_train.sha(root / "prefix/final.pt"),
        "encoder": net.encoder.state_dict(),
        "head": net.head.state_dict(),
    }
    child = {
        "prefix": probe.image_train.sha(root / "fork/resume.pt"),
        "history": state["history"],
    }
    (root / "A3/history.json").write_text(json.dumps(child))
    monkeypatch.setattr(probe.image_on, "_fork", lambda *_: state)
    loaded, _ = probe.frozen(tmp_path, 44, train)
    torch.testing.assert_close(net.head.weight, loaded.head.weight)
    assert not loaded.training and not any(p.requires_grad for p in loaded.parameters())
    with pytest.raises(ValueError, match="fingerprint"):
        probe.frozen(tmp_path, 44, "other")
    state["head"] = {"weight": torch.zeros_like(net.head.weight)}
    with pytest.raises(ValueError, match="weights"):
        probe.frozen(tmp_path, 44, train)
    (root / "fork/resume.pt").write_bytes(b"different")
    with pytest.raises(ValueError, match="fork"):
        probe.frozen(tmp_path, 44, train)


def test_summary_concatenates_before_measuring_the_residual():
    samples = []
    for k in (1, 3):
        samples.append(
            {
                "CE": torch.tensor([[2.0, 1.0]]),
                "A1": torch.tensor([[1.0, 2.0]]),
                "A2": torch.tensor([[0.0, 1.0]]),
                "A7": torch.tensor([[float(k), 1.0]]),
            }
        )
    rows = {
        (row["left"], row["right"]): row for row in probe.summary(samples, 42, 0.05)
    }
    residual = rows["A7-A2", "A2"]
    assert residual["images"] == 2
    assert residual["norm_ratio"] == pytest.approx(math.sqrt(5))
    assert residual["cosine"] == 0
    total = rows["CE+A7", "CE+A2"]
    assert total["difference_over_right"] == pytest.approx(math.sqrt(10) / 4)
