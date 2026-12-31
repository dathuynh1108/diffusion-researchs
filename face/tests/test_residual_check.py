"""Independent scorer contracts for ties and paired errors."""

import numpy as np
import pytest
import torch

from face.studies.residual_check import compare, decisions, equal_error, threshold


def test_long_panel_pair_counts_are_derived_from_identity_count(monkeypatch):
    from pathlib import Path
    from types import SimpleNamespace

    from face.studies import residual_check

    y = torch.arange(4).repeat_interleave(10)
    paths = [Path(f"{i}.png") for i in [0, 1, 2, 18, 19, 20, 36, 37, 54, 55] * 4]
    ds = SimpleNamespace(labels=y.tolist(), paths=paths)
    monkeypatch.setattr(residual_check, "extract", lambda *_: (torch.eye(len(y)), y))
    genuine, imp, within, owner = residual_check.pairs(None, ds, "cpu", 4)
    assert len(genuine) == len(owner) == 180 and within.sum() == 32 and len(imp) == 600
    with pytest.raises(ValueError):
        residual_check.pairs(None, ds, "cpu", 5)


def test_equal_error_handles_boundary_ties_and_horizontal_crossings():
    pos = np.array([1.0, 0.5])
    assert equal_error(pos, np.array([0.1, 0.2])) == 0
    assert equal_error(pos, np.array([0.6, 0.7, 0.8])) == 0.5
    assert equal_error(np.ones(2), np.ones(8)) == 0.5
    assert equal_error(pos, np.array([0.2, 0.5])) == 0.25


def test_boundary_tie_cannot_exceed_budget():
    neg = np.r_[0.8, 0.8, np.zeros(998)]
    cut, accepted = threshold(neg)
    assert accepted == 0 and cut > 0.8
    neg[0] = 0.85
    cut, accepted = threshold(neg)
    assert accepted == 1 and 0.8 < cut < 0.85


def test_pair_counts_do_not_confuse_pairs_and_identities():
    owner = np.array([0, 0, 0, 1, 1, 1])
    within = np.array([True, False, False, True, False, False])
    base = decisions(np.array([0, 0, 1, 1, 1, 0]), np.array([1, 0, 1]), within, 0.5)
    current = decisions(np.array([1, 1, 0, 0, 1, 0]), np.array([0, 1, 1]), within, 0.5)
    result = compare(current, base, within, owner)
    assert result["all"]["fixed"] == result["all"]["lost"] == 2
    assert result["all"]["ids_better"] == result["all"]["ids_worse"] == 1
    assert result["all"]["ids_equal"] == 0
    assert result["within"]["fixed"] == result["across"]["lost"] == 1
    assert result["new_false_accepts"] == result["resolved_false_accepts"] == 1
