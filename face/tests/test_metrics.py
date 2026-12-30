import itertools
import json

import pytest
import torch

from face.metrics import verify


def _separated(n=3):
    embeddings = torch.eye(n).repeat_interleave(2, dim=0)
    labels = torch.arange(n).repeat_interleave(2)
    return embeddings, labels


def test_balanced_accuracy_uses_validation_only_and_equal_pair_classes():
    val = _separated()
    test = (torch.ones_like(val[0]), val[1] + 20)
    basic = verify(val, test, fars=[0.25], min_false_accepts=1)
    scored = verify(val, test, fars=[0.25], min_false_accepts=1, balanced=True)
    assert "balanced_accuracy" not in basic
    point = scored["balanced_accuracy"]
    assert point["threshold"] == verify(val, balanced=True)["balanced_accuracy"]["threshold"]
    assert point["val"]["accuracy"] == 1
    assert point["test"]["true_accepts"] == 3
    assert point["test"]["false_accepts"] == 12
    assert point["test"]["accuracy"] == 0.5
    assert scored["operating_points"] == basic["operating_points"]


def test_balanced_accuracy_prefers_highest_cutoff_at_a_tie():
    z = torch.ones((6, 3))
    labels = torch.arange(3).repeat_interleave(2)
    point = verify((z, labels), balanced=True)["balanced_accuracy"]
    assert point["val"]["accuracy"] == 0.5
    assert point["val"]["false_accepts"] == 0
    assert point["val"]["true_accepts"] == 0


def test_ties_are_not_split_and_test_never_recalibrates():
    val = _separated()
    test = (torch.ones_like(val[0]), val[1] + 100)
    result = verify(val, test, fars=[0.25], min_false_accepts=1)
    assert result["val"]["genuine_pairs"] == 3
    assert result["val"]["impostor_pairs"] == 12
    assert result["val"]["eer"] == 0
    assert result["test"]["eer"] == pytest.approx(0.5)
    point = result["operating_points"][0]
    assert 0 < point["threshold"] <= 1
    assert point["val"]["true_accepts"] == 3
    assert point["val"]["false_accepts"] == 0
    assert point["test"]["false_accepts"] == 12
    assert point["test"]["far"] == 1
    json.dumps(result, allow_nan=False)


def test_counts_cosine_normalization_and_roc_endpoints():
    x = torch.tensor([[2.0, 0], [1, 0], [0, 1], [1, -1]])
    y = torch.tensor([5, 5, 7, 7])
    report = verify((x, y), fars=[0.5], min_false_accepts=1)
    point = report["operating_points"][0]
    assert point["val"] == {"true_accepts": 1, "false_accepts": 2, "tar": 0.5, "far": 0.5}
    assert report["val"]["eer"] == pytest.approx(0.5)
    assert report["val"]["impostor_cosine"]["max"] == pytest.approx(2**-0.5)
    roc = report["val"]["roc"]
    assert roc[0]["tar"] == roc[0]["far"] == 0
    assert roc[-1]["tar"] == roc[-1]["far"] == 1
    assert all(a["threshold"] > b["threshold"] for a, b in itertools.pairwise(roc))


def test_skip_unsupported_far_if_either_split_is_too_small():
    x, y = _separated()
    report = verify((x, y), (x[:4], y[:4] + 10), fars=[0.25, 1e-6], min_false_accepts=2)
    first, second = report["operating_points"]
    assert not first["supported"] and "test" in first["reason"]
    assert not second["supported"] and "threshold" not in second


def test_identity_bootstrap_reproducible():
    val = _separated(8)
    test = (val[0], val[1] + 100)
    kwargs = {"fars": [0.2], "bootstrap": 30, "seed": 19}
    result = verify(val, test, **kwargs)
    assert result == verify(val, test, **kwargs)
    assert result["bootstrap"]["valid_draws"] > 1
    point = result["operating_points"][0]
    assert point["val"]["far_ci95"] == [0.0, 0.0]
    assert point["test"]["tar_ci95"] == [1.0, 1.0]
    json.dumps(result, allow_nan=False)


def test_guard_before_allocation_and_reject_invalid_inputs():
    x, y = _separated()
    with pytest.raises(ValueError, match="max_pairs"):
        verify((x, y), max_pairs=14)
    with pytest.raises(ValueError, match="genuine and impostor"):
        verify((x, y * 0))
    with pytest.raises(ValueError, match="genuine and impostor"):
        verify((x, torch.arange(len(y))))
    with pytest.raises(ValueError, match="finite and nonzero"):
        verify((x * 0, y))
    with pytest.raises(ValueError, match="fars"):
        verify((x, y), fars=[0.0])
