"""Synthetic checks for the paired tail audit. No cached data are read."""

import numpy as np
import pytest
from face.reviews.teacher_study.analysis.cfp import Panel, unit
from face.reviews.teacher_study.analysis.tail import decompose, run
from face.reviews.teacher_study.analysis.transfer import run as transfer
from numpy.testing import assert_allclose


def test_gain_in_mean_margin_with_lost_acceptance_and_changed_impostor():
    # Owner 1 loses despite higher genuine score and larger positive margin.
    a = np.array([[0.80, 0.55], [0.20, 0.51]])
    b = np.array([[0.99, 0.58], [0.15, 0.60]])
    row = decompose(a, b, 0.50, 0.60)
    assert row["tp_base"] == row["tp_candidate_at_base"] == 2
    assert row["tp_candidate"] == row["tp_base_at_candidate"] == 1
    assert row["lost"] == row["lost_despite_score_up"] == 1
    assert row["lost_despite_margin_up"] == row["lost_still_beating_rival"] == 1
    assert row["owners_worse"] == 1 and row["owners_better"] == 0
    assert row["fa_base"] == row["fa_candidate_at_base"] == row["fa_removed"] == 1
    assert row["fa_candidate"] == row["fa_base_at_candidate"] == 0
    assert_allclose(row["margin_lost_part"], 0.07)
    assert_allclose(row["margin_kept_part"], 0.08)
    assert_allclose(row["delta_avg_margin"], 0.15)
    assert_allclose(row["delta_avg_clearance"], 0.04)


def test_same_budget_with_repeated_impostor_pairs_and_ties():
    a = np.array([[[0.5, 0.6], [0.2, 0.9]], [[0.7, 0.8], [0.3, 0.3]]])
    b = np.array([[[0.6, 0.1], [0.7, 0.9]], [[0.5, 0.8], [0.3, 0.3]]])
    row = decompose(a, b, 0.5, 0.5)
    assert row["fixed"] == row["lost"] == 1
    assert row["owners_better"] == row["owners_worse"] == 0
    assert row["fa_base"] == row["fa_candidate"] == 2
    assert row["fa_new"] == row["fa_removed"] == 1
    assert row["fa_base_pairs"] == 1 and row["fa_candidate_pairs"] == 2


@pytest.mark.parametrize("bad", [np.eye(3), np.full((2, 2), np.nan)])
def test_bad_scores(bad):
    with pytest.raises(ValueError):
        decompose(np.eye(2), bad, 0.5, 0.4)


def test_synthetic_pilot_reconciles_all_transfer_contrasts():
    rng = np.random.default_rng(817)
    data = {"demo": Panel(unit(rng.normal(size=(474, 14, 8))), np.zeros((474, 14)))}
    table = {(r["case"], r["rule"], r["denom"], r["method"]): r for r in transfer(data)}
    rows = run(data)
    assert len(rows) == 12
    for r in rows:
        key = r["case"], r["rule"], r["denom"]
        a = table[*key, r["base"]]
        b = table[*key, r["method"]]
        assert r["tp_candidate"] - r["tp_base"] == b["tp"] - a["tp"]
        assert r["fixed"] - r["lost"] == b["tp"] - a["tp"]
        assert r["fa_new"] - r["fa_removed"] == b["fa"] - a["fa"]
        assert r["base_cut"] == a["threshold"] and r["candidate_cut"] == b["threshold"]
        assert_allclose(r["delta_avg_margin"], b["margin"] - a["margin"], atol=1e-13)
        parts = sum(value for name, value in r.items() if name.endswith("_part"))
        assert_allclose(parts, r["delta_avg_margin"], atol=1e-13)
        assert all(np.isscalar(value) for value in r.values())
