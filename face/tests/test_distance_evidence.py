"""Audit published aggregates without loading images, embeddings or a GPU."""

import csv
from collections import defaultdict
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1] / "reviews" / "distance"
PREFIXES = ("", "gate_", "matched_", "gate_matched_")


def rows(path):
    with (ROOT / path).open(encoding="utf-8", newline="") as stream:
        return list(csv.DictReader(stream))


def indexed(folder):
    return {(r["pool"], r["method"]): r for r in rows(folder + "/summary.csv")}


@pytest.mark.parametrize(
    ("folder", "methods", "pools"),
    [("grid", 27, 12), ("mechanism", 32, 4), ("horizon", 20, 4), ("real", 54, 4)],
)
def test_published_budgets_and_counts(folder, methods, pools):
    sums = indexed(folder)
    detail = defaultdict(list)
    budgets = {}
    for row in rows(folder + "/panels.csv"):
        detail[row["pool"], row["method"]].append(row)
        if row["method"] == "cosine":
            budgets[row["pool"], row["panel"]] = int(row["false_accepts"])
    assert detail.keys() == sums.keys() and len(sums) == methods * pools
    for (pool, method), group in detail.items():
        assert [int(r["panel"]) for r in group] == list(range(1, 11))
        total = sums[pool, method]
        assert (int(total["genuine"]), int(total["impostor"])) == (105600, 9100800)
        for r in group:
            budget = budgets[pool, r["panel"]]
            for prefix in ("matched_", "gate_matched_"):
                assert int(r[prefix + "false_accepts"]) <= budget
            if method == "cosine":
                for prefix in PREFIXES:
                    assert r[prefix + "true_accepts"] == r["true_accepts"]
                    assert r[prefix + "false_accepts"] == r["false_accepts"]
        for key in group[0].keys() - {"panel", "pool", "method", "rank"}:
            assert sum(int(r[key]) for r in group) == int(total[key])
        assert float(total["rank"]) == pytest.approx(sum(float(r["rank"]) for r in group) / 10)
        for p in PREFIXES:
            for rate, count, pairs in (
                ("tar", "true_accepts", "genuine"),
                ("far", "false_accepts", "impostor"),
            ):
                expected = int(total[p + count]) / int(total[pairs])
                assert float(total[p + rate]) == pytest.approx(expected)
    rates = rows(folder + "/calibration.csv")
    assert len(rates) == methods
    for row in rates:
        assert int(row["calibration_false_accepts"]) <= int(row["calibration_budget"])
    for row in rows(folder + "/crossover.csv"):
        states = (
            "follows_coverage",
            "opposes_coverage",
            "always_right",
            "always_wrong",
            "any_ties",
        )
        assert sum(int(row[key]) for key in states) == int(row["triples"])


def test_earlier_routed_counts_reproduced():
    current = indexed("grid")
    names = {
        "cosine": "cosine",
        "centroid": "centroid",
        "h3": "h3_a0",
        "h3_sym": "sym_a0",
        "h2_sym": "h2_sym",
    }
    checked = set()
    for study in ("cpu", "depth"):
        for prev in rows(f"../routing/{study}/rates.csv"):
            if prev["method"] not in names:
                continue
            key = prev["pool"], names[prev["method"]]
            item = current[key]
            assert item["gate_true_accepts"] == prev["accepted_genuine"]
            assert item["gate_false_accepts"] == prev["accepted_impostor"]
            for prefix in ("true", "false"):
                field = f"matched_{prefix}_accepts"
                assert item["gate_" + field] == prev[field]
            checked.add(key)
    assert len(checked) == 15


def test_domain_audit_reproduces_both_ungated_baselines():
    audit = rows("real/shift.csv")
    assert [r["dataset"] for r in audit] == ["digiface", "ms1mv2", "ms1mv2_centered"]
    for row, folder in zip(audit[:2], ("grid", "real"), strict=True):
        direct = indexed(folder)["covered", "cosine"]
        for field in ("true_accepts", "false_accepts", "tar", "far"):
            assert row[field] == direct[field]
    assert float(audit[2]["mean_vector_norm"]) < float(audit[1]["mean_vector_norm"])


def test_swap_panels_keep_the_same_triples_and_direct_ranking():
    for path, n in (("swap.csv", 542), ("real/swap.csv", 800)):
        table = rows(path)
        baseline = {r["panel"]: r for r in table if r["method"] == "cosine"}
        assert len(baseline) == 10 and len(table) == 270
        assert sum(int(r["triples"]) for r in baseline.values()) == n
        for row in table:
            assert row["triples"] == baseline[row["panel"]]["triples"]
            loss = float(row["sham_absent"]) - float(row["impostor"])
            assert float(row["absent_excess_loss"]) == pytest.approx(loss)
            if row["method"] == "cosine":
                assert row["impostor"] == row["genuine"] == row["both"] == row["absent"]


def test_complete_distance_grid_and_overlapping_implementations():
    early, middle, late = (indexed(s) for s in ("grid", "mechanism", "horizon"))
    common = early.keys() & middle.keys()
    assert len(common) == 20
    for key in common:
        assert early[key] == middle[key]
    tables = early | middle | late
    for pool in ("covered", "half", "opposite", "external"):
        expected = {
            f"{family}{t}_a{tag}"
            for family in ("dd", "ref")
            for t in (1, 2, 3, 4, 8, 16, 32, 64, 128)
            for tag in ("0", "05", "1")
        }
        assert {m for g, m in tables if g == pool and m.startswith(("dd", "ref"))} == expected


def test_joint_screen_has_no_surviving_teacher():
    results = indexed("grid") | indexed("mechanism") | indexed("horizon")
    methods = {m for g, m in results if g == "covered"}
    assert len(methods) == 72
    pools = ("covered", "half")
    winners = {
        m
        for m in methods
        if all(
            int(results[g, m]["gate_matched_true_accepts"])
            > int(results[g, "centroid"]["gate_matched_true_accepts"])
            for g in pools
        )
    }
    assert winners == {"h2_sym", "sym_a0", "sym_a05", "sym_a1", "h3_a05", "cross_a0", "cross_a05"}
    for pool in pools:
        assert {
            int(results[pool, m]["gate_matched_false_accepts"])
            for m in winners | {"cosine", "centroid"}
        } == {9336}
    losses = defaultdict(list)
    for row in rows("swap.csv"):
        losses[row["method"]].append(float(row["sham_absent"]) - float(row["impostor"]))
    for m in winners:
        assert len(losses[m]) == len(losses["centroid"]) == 10
        assert sum(losses[m]) > sum(losses["centroid"])
