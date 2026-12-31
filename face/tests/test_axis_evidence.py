"""Check the published tables against independent scorers and audit constraints."""

import csv
import itertools
import json
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1] / "reviews" / "robust"


def rows(path):
    with (ROOT / path).open(encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f))


def load(path):
    return json.loads((ROOT / path).read_text(encoding="utf-8"))


def core():
    return {
        (r["method"], r["rule"]): r
        for r in rows("audit/decisions.csv")
        if r["selection"] == "extent" and r["model"] == "mbf" and float(r["target"]) == 1e-4
    }


def test_audit_is_a_fresh_roster_scored_twice():
    source = load("audit/metadata.json")["source"]
    former = load("../local/axis/metadata.json")["source"]
    prior = load("prior/metadata.json")["panels"][-1]
    assert source["permutation_range"] == [former["reserve_range"][1], 20960]
    assert source["prior_ordered_rgb_sha256"] == [
        *former["prior_ordered_rgb_sha256"],
        former["ordered_rgb_sha256"],
    ]
    assert source["unique_images"] == source["accepted"] + source["failed"] == 64000
    assert source["cross_panel_exact_rgb_overlap"] == 0
    assert prior == {k: source[k] for k in prior}
    audit = core()
    common = 0
    for r in rows("prior/decisions.csv"):
        if (r["method"], r["rule"]) not in audit:
            continue
        row = audit[r["method"], r["rule"]]
        assert float(r["cut"]) == pytest.approx(float(row["cut"]), abs=1e-10)
        assert r["false_accepts"] == row["fa"]
        for field in ("queries", "impostors", "correct", "fix", "broken"):
            assert row[field] == r[field]
        common += 1
    assert common == 6


def test_each_quintile_accounts_for_the_pooled_decisions():
    audit = core()
    risk = rows("audit/risk.csv")
    assert len(audit) == 12
    for (name, rule), row in audit.items():
        strata = [r for r in risk if r["method"] == name and r["rule"] == rule]
        assert [int(r["quintile"]) for r in strata] == [1, 2, 3, 4, 5]
        for left, right in itertools.pairwise(strata):
            assert float(left["c_max"]) <= float(right["c_min"])
        for key in (
            "queries",
            "impostors",
            "fa",
            "correct",
            "fix",
            "broken",
            "labels_better",
            "labels_worse",
        ):
            assert sum(int(r[key]) for r in strata) == int(row[key])
        if rule == "roc":
            assert int(row["fa"]) == int(1e-4 * int(row["impostors"]))
        before = audit["mean", rule]
        assert int(row["correct"]) - int(before["correct"]) == int(row["fix"]) - int(row["broken"])
    diagnostic = {r["method"]: r for r in rows("audit/conditional.csv")}
    assert diagnostic["mean"]["correct"] == diagnostic["spread"]["correct"]
    assert diagnostic["spread"]["broken"] == diagnostic["spread"]["fix"] == "0"


def test_budget_sensitivities_and_paired_effects():
    table = rows("audit/decisions.csv")
    assert len(table) == 30
    for r in table:
        if r["rule"] == "roc":
            assert int(r["fa"]) == int(float(r["target"]) * int(r["impostors"]))
        assert float(r["tar"]) == pytest.approx(int(r["correct"]) / int(r["queries"]))
    audit = core()
    comparisons = rows("audit/paired.csv")
    primary = {(r["method"], r["reference"]) for r in comparisons if float(r["coverage"]) == 0.975}
    assert primary == {("full", "spread"), ("spread", "mean")}
    for r in comparisons:
        new, base = audit[r["method"], "roc"], audit[r["reference"], "roc"]
        delta = int(new["correct"]) - int(base["correct"])
        assert delta == int(r["fix"]) - int(r["broken"])
        assert float(r["roc_change"]) == pytest.approx(delta / int(new["queries"]))
        for key in ("roc", "tar", "far"):
            assert float(r[key + "_low"]) <= float(r[key + "_high"])
