"""Reconcile the public aggregates without opening any private image or vector."""

import csv
import json
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1] / "reviews" / "motion"


def rows(file):
    with (ROOT / file).open(encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f))


def test_distinct_panels():
    a, b = [
        json.loads((ROOT / k / "panel.json").read_text())["source"] for k in ("scores", "replica")
    ]
    assert a["reserve_range"][1] == b["permutation_range"][0]
    assert b["first_ordered_rgb_sha256"] == a["ordered_rgb_sha256"]
    assert b["cross_panel_exact_rgb_overlap"] == 0
    assert all(
        meta["unique_images"] == meta["accepted"] + meta["failed"] == 32000 for meta in (a, b)
    )


@pytest.mark.parametrize("folder", ["scores", "replica"])
def test_order_all_labels(folder):
    lookup = {(r["model"], r["group"], r["method"]): r for r in rows(folder + "/order.csv")}
    for (encoder, group, method), r in lookup.items():
        ref = lookup[encoder, group, "shared"]
        assert int(r["labels"]) == int(ref["labels"])
        assert float(r["hits"]) / int(r["labels"]) == pytest.approx(float(r["rate"]))
        if r["gains"]:
            assert float(r["hits"]) - float(ref["hits"]) == int(r["gains"]) - int(r["losses"])
        if method == "reversed":
            assert float(r["hits"]) + float(lookup[encoder, group, "own"]["hits"]) == int(
                r["labels"]
            )
        if group == "all":
            meta = json.loads((ROOT / folder / "panel.json").read_text())["support"]
            support = meta["test"] if folder == "scores" else meta
            assert int(r["labels"]) == support["kept"]


@pytest.mark.parametrize(
    "file", ["scores/verification.csv", "scores/roc.csv", "replica/verification.csv"]
)
def test_decision_accounting(file):
    records = rows(file)

    def key(r):
        return (r["model"], r.get("rule"), r.get("target"))

    refs = {key(r): r for r in records if r["method"] == "mean"}
    for r in records:
        n = int(r["genuine"])
        assert int(r["impostors"]) == n * (n - 1)
        ref = refs[key(r)]
        assert int(r["ta"]) - int(ref["ta"]) == int(r["fixed"]) - int(r["broken"])
        assert int(r["fa"]) - int(ref["fa"]) == int(r["added_fa"]) - int(r["removed_fa"])
        assert float(r["tar"]) == pytest.approx(int(r["ta"]) / n)
        assert float(r["far"]) == pytest.approx(int(r["fa"]) / int(r["impostors"]))
        if file == "scores/roc.csv" or r.get("rule") == "roc":
            assert int(r["fa"]) == int(float(r.get("target", 0.001)) * int(r["impostors"]))


def test_coefficients_match_fit_decisions():
    table = rows("scores/fit.csv")
    for variant in ("signed", "order_free"):
        for model in ("mbf", "a0"):
            subset = [r for r in table if r["model"] == model and r["variant"] == variant]
            assert [r for r in subset if r["selected"] == "True"] == [
                max(subset, key=lambda r: (int(r["ta"]), -float(r["weight"])))
            ]
