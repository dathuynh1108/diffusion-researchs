"""Spot-check the post hoc experiment that prevents reallocating errors between bands."""

import csv
from pathlib import Path

import numpy as np

from face.studies import axis_budget as ab


def test_column_budgets_use_claimed_group_and_preserve_global_mean():
    n = 150
    rng = np.random.default_rng(541)
    groups = np.arange(n) % 5
    tables = {k: ab.GroupTail(n, 2) for k in ("mean", "other")}
    values = rng.normal(size=(2, n, n))
    other = values + rng.normal(scale=0.25, size=values.shape)
    for method, views in zip(tables, (values, other), strict=True):
        for view in views:
            tables[method].add(view)
    global_cuts, local = ab.bins(tables, groups)
    np.testing.assert_array_equal(global_cuts["mean"], local["mean"])
    off = ~np.eye(n, dtype=bool)
    for k in range(5):
        subset = off & (groups == k)[None, :]
        budget = (values[:, subset] > tables["mean"].cut()).sum()
        scores = other[:, subset].ravel()
        assert local["other"][k] == np.sort(scores)[::-1][budget]
        assert (scores > local["other"][k]).sum() == budget
    assert len(list(ab.paired(tables, groups, draws=10))) == 6


def test_report_matches_original_claimed_template_bands():
    root = Path(__file__).resolve().parents[1] / "reviews/robust"
    with (root / "budget/groups.csv").open() as f:
        raw = list(csv.DictReader(f))
    assert len(raw) == 80
    data = {(r["mode"], r["method"], r["quintile"]): r for r in raw}
    for r in raw:
        mean = data[r["mode"], "mean", r["quintile"]]
        assert int(r["correct"]) - int(mean["correct"]) == int(r["fix"]) - int(r["broken"])
        if r["mode"] == "roc_group":
            assert r["fa"] == mean["fa"]
    with (root / "audit/risk.csv").open() as f:
        for r in csv.DictReader(f):
            if r["method"] not in ab.METHODS or r["rule"] != "roc":
                continue
            replay = data["roc_global", r["method"], r["quintile"]]
            for field in ("labels", "correct", "fa", "fix", "broken", "impostors"):
                assert replay[field] == r[field]
