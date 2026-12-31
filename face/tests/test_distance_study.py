"""Synthetic checks on score decisions, panel summaries and gallery interventions."""

import numpy as np
import pytest

from face.studies import distance_study as study


def test_raw_and_gated_budgets_exclude_boundary_ties_and_keep_fallbacks():
    genuine = np.array([9, 8, 7, 6, 5, 4])
    impostor = np.array([9, 8, 8, 7, 6, 4])
    dp = np.array([1, 0, 1, 1, 0, 1], dtype=bool)
    dn = np.array([1, 1, 0, 0, 0, 0], dtype=bool)
    rp = np.array([1, 1, 1, 1, 0, 0], dtype=bool)
    rn = np.array([0, 1, 1, 1, 0, 0], dtype=bool)
    # Raw budget 2 and routed budget 1 both land inside the tie at 8.
    # The gate also keeps one direct genuine and one direct impostor.
    assert study.counts(genuine, impostor, 8, dp, dn, rp, rn) == {
        "true_accepts": 2,
        "false_accepts": 3,
        "matched_true_accepts": 1,
        "matched_false_accepts": 1,
        "gate_true_accepts": 3,
        "gate_false_accepts": 3,
        "gate_matched_true_accepts": 2,
        "gate_matched_false_accepts": 1,
    }


def test_matched_budget_extremes_and_no_eligible_impostor():
    genuine = np.array([3, 2, 1, 0])
    impostor = np.array([2, 1])
    assert study.matched_counts(genuine, impostor, 0, 2) == (1, 0)
    assert study.matched_counts(genuine, impostor, 2, 2) == (4, 2)
    assert study.matched_counts(genuine, impostor[:0], 0, 2) == (2, 0)
    dp, dn = genuine >= 2, impostor >= 2
    out = study.counts(genuine, impostor, 0, dp, dn, genuine >= 1, impostor > 2)
    assert out["gate_true_accepts"] == 3
    assert out["gate_matched_true_accepts"] == 2
    assert out["gate_matched_false_accepts"] == 1


def test_cosine_keeps_its_deployed_cutoff_even_on_a_flat_far_interval():
    genuine = np.array([0.9, 0.8, 0.7])
    impostor = np.array([0.95, 0.6])
    dp, dn = genuine >= 0.9, impostor >= 0.9
    route = (genuine >= 0.8, impostor >= 0.6)
    assert study.matched_counts(genuine, impostor, 1, 1) == (3, 1)
    fixed = study.counts(genuine, impostor, 0.9, dp, dn, *route, direct=True)
    assert set(fixed.values()) == {1}
    with pytest.raises(ValueError, match="Changed direct threshold"):
        study.counts(genuine, impostor, 0.8, dp, dn, *route, direct=True)


def test_ranking_credits_half_ties_and_summary_averages_panels_but_pools_rates():
    matrix = np.array([[0, 1, 0], [1, 0, 1], [0, 1, 0]])
    triples = np.array([[0, 1, 2], [1, 0, 0], [2, 2, 1]])
    assert study.ranking(matrix, triples) == {
        "triples": 3,
        "wins": 1,
        "ties": 1,
        "rank": 0.5,
    }
    rows = []
    for i in range(1, 11):
        row = {
            "panel": i,
            "method": "dd2_a0",
            "pool": "half",
            "genuine": 5 * i,
            "impostor": 10 * i,
        }
        row.update(triples=i, wins=i if i == 1 else 0, ties=0, rank=float(i == 1))
        for j, prefix in enumerate(("", "matched_", "gate_", "gate_matched_"), 1):
            row[prefix + "true_accepts"] = j
            row[prefix + "false_accepts"] = 5 - j
        rows.append(row)
    [total] = study.summary(rows)
    assert total["rank"] == pytest.approx(0.1)
    assert total["triples"] == 55 and total["wins"] == 1
    for j, prefix in enumerate(("", "matched_", "gate_", "gate_matched_"), 1):
        assert total[prefix + "tar"] == pytest.approx(10 * j / 275)
        assert total[prefix + "far"] == pytest.approx(10 * (5 - j) / 550)
    with pytest.raises(ValueError, match="Missing panel"):
        list(study.summary(rows[:-1]))


def test_galleries_swap_identity_coverage_without_reusing_endpoints():
    # Each coordinate encodes both the identity and its source view.
    codes = np.arange(160 * 20).reshape(160, 20, 1)
    block = np.broadcast_to(codes, (160, 20, 512))
    people = np.random.default_rng(14).permutation(160)
    expected = {}
    for name, count in (
        ("covered", 80),
        ("three_quarters", 60),
        ("half", 40),
        ("quarter", 20),
        ("external", 0),
    ):
        ids = np.where(np.arange(80) < count, people[:80], people[80:])
        values = codes[ids, 12:, 0].ravel()
        expected[name] = values
        if count in (0, 40, 80):
            expected[name + "_four"] = values[::2]
            expected[name + "_copies"] = np.repeat(values[::2], 2)
    opposite = np.concatenate([people[40:80], people[120:]])
    expected["opposite"] = codes[opposite, 12:, 0].ravel()
    for name, reference in study.galleries(block, people):
        values = expected.pop(name)
        assert reference.shape == (len(values), 512)
        assert reference.dtype == np.float64
        np.testing.assert_array_equal(reference[:, 0], values)
    assert not expected
    with pytest.raises(ValueError, match="Invalid panel"):
        list(study.galleries(block, np.zeros(160, dtype=int)))


def test_custom_gate_requires_both_endpoints_and_includes_equality(monkeypatch):
    # One synthetic row per slot and two slots per identity keep this check small.
    labels = np.repeat(np.arange(40), 2)
    same = labels[:, None] == labels
    monkeypatch.setattr(study, "LABELS", labels)
    monkeypatch.setattr(study, "POS", same & ~np.eye(len(labels), dtype=bool))
    monkeypatch.setattr(study, "NEG", ~same)
    views = np.zeros((1600, 1, 512))
    views[:, 0, 1] = 1
    ids = np.random.default_rng(study.SEED).permutation(1600).reshape(10, 160)
    views[ids[:, :3], 0, :2] = [1, 0]
    # The first three pass exactly at 0.75. All others would pass the default gate.
    ref = np.zeros((2, 512))
    ref[:, :3] = [0.75, 0.6, np.sqrt(1 - 0.75**2 - 0.6**2)]
    monkeypatch.setattr(study, "galleries", lambda block, people: [("covered", ref)])

    def reject_all(q, r):
        return {"reject": np.zeros((len(q), len(q)))}

    rows, swaps = study.evaluate(views, {"cosine": 0, "reject": 1}, scorer=reject_all, gate=0.75)
    assert len(rows) == 10 and not swaps
    for row in rows:
        assert row["passes"] == 3
        assert row["eligible_genuine"] == 2
        assert row["eligible_impostor"] == 4
        assert row["gate_true_accepts"] == row["genuine"] - 2
        assert row["gate_false_accepts"] == row["impostor"] - 4
