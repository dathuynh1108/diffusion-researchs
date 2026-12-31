"""Reconcile the published verification counts without private images or features."""

import csv
import json
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1] / "reviews" / "local"


def rows(path):
    with (ROOT / path).open(encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f))


def test_screening_counts_and_independent_draw_replay():
    records = rows("scores/verification.csv")
    lookup = {(r["model"], r["probe"], r["method"], r["rule"], r["target"]): r for r in records}
    assert len(lookup) == len(records) == 216
    for (model, probe, _, rule, far), r in lookup.items():
        base = lookup[model, probe, r["baseline"], rule, far]
        assert int(r["ta"]) - int(base["ta"]) == int(r["fixed"]) - int(r["broken"])
        assert int(r["fa"]) - int(base["fa"]) == int(r["added_fa"]) - int(r["removed_fa"])
        n = int(r["genuine"])
        assert int(r["impostors"]) == n * (n - 1)
        if rule == "roc":
            assert int(r["fa"]) == int(float(far) * n * (n - 1))
    replay = [r for r in rows("draws/summary.csv") if r["control"] == "first2"]
    assert len(replay) == 8
    for r in replay:
        span = lookup[r["model"], r["probe"], "span", "roc", r["target_far"]]
        assert (span["ta"], span["fa"]) == (r["span_ta"], r["span_fa"])
        assert int(span["fixed"]) == float(r["mean_gain"])
        assert int(span["broken"]) == float(r["mean_harm"])


def test_panel_provenance_and_support():
    first = json.loads((ROOT / "scores/metadata.json").read_text())["holdout"]
    meta = json.loads((ROOT / "axis/metadata.json").read_text())
    second = meta["source"]
    assert second["prior_ordered_rgb_sha256"] == [
        *first["prior_ordered_rgb_sha256"],
        first["ordered_rgb_sha256"],
    ]
    assert first["reserve_range"][1] <= second["permutation_range"][0]
    for panel in first, second:
        assert panel["cross_panel_exact_rgb_overlap"] == 0
        assert panel["unique_images"] == panel["sampled_ids"] * panel["views_per_id"] == 64000
        assert panel["accepted"] + panel["failed"] == panel["unique_images"]
    assert meta["test_kept"] == 3999
    assert meta["calibration_kept"] == meta["fit"]["labels"] == 2000


def test_axis_paired_changes_at_equal_impostor_budget():
    records = rows("axis/decisions.csv")
    idx = {(r["model"], r["selection"], r["method"], r["rule"]): r for r in records}
    assert len(idx) == len(records) == 44
    rank = rows("axis/rank.csv")
    assert len(rank) == 22
    top = {(r["model"], r["selection"], r["method"]): r for r in rank}
    for (model, selection, method, rule), r in idx.items():
        n = int(r["labels"])
        assert int(r["queries"]) == n * 8 == 31992
        assert int(r["impostors"]) == n * (n - 1) * 8
        assert float(r["ta_rate"]) == pytest.approx(int(r["correct"]) / int(r["queries"]))
        assert float(r["far"]) == pytest.approx(int(r["false_accepts"]) / int(r["impostors"]))
        if rule == "roc":
            assert int(r["false_accepts"]) == int(int(r["impostors"]) * 1e-4)
        for t, base in [
            (r, idx[model, selection, "mean", rule]),
            (top[model, selection, method], top[model, selection, "mean"]),
        ]:
            assert int(t["correct"]) - int(base["correct"]) == int(t["fix"]) - int(t["broken"])
    pairs = rows("axis/paired.csv")
    assert len(pairs) == 16
    for r in pairs:
        key = r["model"], r["selection"]
        alt = idx[key + (r["method"], "roc")]
        base = idx[key + (r["reference"], "roc")]
        assert r["correct"] == alt["correct"]
        net = int(alt["correct"]) - int(base["correct"])
        assert net == int(r["fix"]) - int(r["broken"])
        assert float(r["roc_change"]) == pytest.approx(net / int(alt["queries"]))
        for field in ("roc", "tar", "far"):
            assert float(r[field + "_low"]) <= float(r[field + "_high"])
