import json

import pytest
import torch

from face.probe import probe


def test_probe_fallback_and_uniform_walk():
    labels = torch.tensor([5, 5, 7, 7, 9])
    embeddings = torch.ones(5, 3)
    result = probe(embeddings, labels, p=16, k=8)
    assert (result["p"], result["k"]) == (2, 2)
    assert result["effective_rank"] == 0
    one = result["steps"]["1"]
    assert one["leak"] == pytest.approx(2 / 3)
    assert one["first_exit"] == pytest.approx(one["leak"])
    assert one["effective_neighbors"] == pytest.approx(3)
    for step in result["steps"].values():
        assert step["leak"] <= step["first_exit"] + 1e-12
        assert step["self_mass"] + step["leak"] + step["nonself_positive"] == pytest.approx(1)
    assert "skipped" in probe(embeddings[:3], labels[:3], p=2, k=2)
    json.dumps(result, allow_nan=False)


def test_fragmentation_remains_visible_when_leak_is_small():
    # Four views per identity, split into two isolated pairs.
    embeddings = torch.eye(8).repeat_interleave(2, dim=0)
    labels = torch.arange(4).repeat_interleave(4)
    args: dict = {"p": 3, "k": 4, "epsilon": 0.1}
    result = probe(embeddings, labels, **args)
    assert result == probe(embeddings, labels + 10, **args)
    assert result["effective_rank"] == pytest.approx(5)
    assert result["steps"]["1"]["positive_coverage_1pct"] == pytest.approx(1 / 3)
    two = result["steps"]["2"]
    assert two["leak"] < 1e-5
    assert two["self_mass"] > 0.999
    assert two["positive_coverage_1pct"] == 0
