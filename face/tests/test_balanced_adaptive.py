"""Synthetic checks of the fixed validation choices and six-effect test band."""

import csv

import numpy as np
import pytest
from numpy.testing import assert_allclose

from face.studies import balanced_adaptive as study


def test_selection_depends_only_on_reweighted_validation_endpoints(tmp_path):
    path = tmp_path / "val.csv"
    with path.open("w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(("seed", "alpha", "log_same", "log_cross", "log_all"))
        for a in reversed(study.balanced_wccn.ALPHAS):
            same, cross = {0.1: (1, 0), 0.01: (0, 1)}.get(a, (0, 0))
            for seed in (42, 43, 44, 45, "mean"):
                writer.writerow((seed, a, same, cross, 1 if a == 10 else 0))
    chosen = study.select(study._validation(path))
    assert list(chosen) == [0, 0.25, 0.5, 0.75, 6 / 7, 1]
    assert list(chosen.values()) == [0.1, 0.1, 0.01, 0.01, 0.01, 0.01]
    with path.open("a") as f:
        f.write("42,0.01,0,1,0\n")
    with pytest.raises(ValueError, match="Duplicate"):
        study._validation(path)


def test_max_centered_error_over_six_paired_effects_and_decision_loss():
    rng = np.random.default_rng(7845)
    validation = {0.03: np.array([0.9, 0.7]), 0.1: np.array([0.7, 0.9])}
    chosen = study.select(validation)
    controls = {k: rng.random((4, 2, 1001)) for k in validation}
    validation["graph"] = np.array([0.78, 0.86])
    graph = rng.random((4, 2, 1001))
    rows = study._compare(chosen, validation, graph, controls)
    expected = []
    for row in rows:
        p, a = row["p"], row["alpha"]
        weight = np.array([1 - p, p])
        seeds = weight @ (graph - controls[a])
        effect = seeds.mean(0)
        expected.append(effect)
        assert row["positive"] == np.sum(seeds[:, 0] > 0)
        assert row["reps"] == 1000
        assert_allclose(row["delta"], effect[0])
        assert_allclose([row["lo"], row["hi"]], np.quantile(effect[1:], [0.025, 0.975]))
        oracle = max(row["graph_log_tar"], row["wccn_log_tar"])
        winner = (
            "graph" if weight @ (validation["graph"] - validation[a]) > 0 else "wccn"
        )
        assert row["select"] == winner
        assert_allclose(row["loss"], oracle - row[winner + "_log_tar"], atol=1e-15)
    deviations = [max(abs(d[i] - d[0]) for d in expected) for i in range(1, 1001)]
    radius = np.quantile(deviations, 0.95)
    for row in rows:
        assert_allclose(row["sim_lo"], row["delta"] - radius)
        assert_allclose(row["sim_hi"], row["delta"] + radius)


def test_run_evaluates_only_selected_strengths_after_validation(tmp_path, monkeypatch):
    means = {a: np.array([0.75, 0.75]) for a in study.balanced_wccn.ALPHAS}
    means[0.03] = np.array([0.84, 0.86])
    monkeypatch.setattr(study, "_validation", lambda path: means.copy())
    monkeypatch.setattr(
        study.image_verify, "_draws", lambda *args: (np.ones((3, 1)), np.ones((3, 1)))
    )
    calls = []

    class Head:
        def __init__(self, name):
            self.name = name

        def encode(self, split):
            calls.append((split, self.name))
            return np.array([0.76, 0.88]) if self.name == "graph" else means[self.name]

    def measure(values, weights, cuts=None):
        return {"log": np.repeat(values[:, None], 3, axis=1), "threshold": np.zeros(3)}

    monkeypatch.setattr(study.bs, "measure", measure)
    monkeypatch.setattr(study.CompactHead, "load", lambda path: Head("graph"))
    monkeypatch.setattr(study.balanced_wccn, "_split", lambda path, split: split)
    monkeypatch.setattr(
        study.balanced_wccn,
        "_inputs",
        lambda *args: (None, {a: Head(a) for a in means}),
    )
    study.run(tmp_path, tmp_path, tmp_path / "adaptive.csv")
    assert calls == [
        (split, a)
        for split in ("val", "test")
        for _ in range(4)
        for a in ("graph", 0.03)
    ]
