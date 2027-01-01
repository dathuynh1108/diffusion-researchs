"""Synthetic checks of seed pairing and the fixed sequence in IMAGE_PLAN.md."""

import csv
import sys
import weakref
from itertools import product

import numpy as np
import pytest
from numpy.testing import assert_allclose

from face.studies import image_report as report


def _results(reps=1000):
    result = {
        (seed, arm): {key: np.full(reps + 1, 0.6) for key in report.METRICS}
        for seed, arm in product(report.SEEDS, report.ARMS)
    }
    for seed in report.SEEDS:
        move = result[seed, "Move"]
        move["tar_1000"] += 0.003
        move["roc_1000"] += 0.0005
        # A better secondary control must not stop the primary sequence.
        result[seed, "A5v2"]["tar_1000"] += 0.02
    return result


def test_complete_study_and_paired_percentiles_after_seed_averaging():
    results = _results()
    gains = [0.005, 0.005, 0.005, -0.003]
    noise = np.linspace(-0.03, 0.03, 1000)
    for k, seed in enumerate(report.SEEDS):
        move = results[seed, "Move"]["tar_1000"]
        move[0] = 0.6 + gains[k]
        move[1:] += noise * (-1) ** k
        # A common shift cancels in the contrast, but not in the arm interval.
        for arm in report.ARMS:
            results[seed, arm]["tar_1000"][1:] += noise
    metrics, contrasts, decisions = report.summaries(results)
    assert len(metrics) == 25
    assert len(contrasts) == 7 * 5 * 9
    assert {(r["method"], r["control"]) for r in contrasts} == {
        ("Move", "A0"),
        ("Move", "Cut"),
        ("Move", "U"),
        ("Move", "A5v2"),
        ("U", "A0"),
        ("Cut", "A0"),
        ("A5v2", "A0"),
    }
    mean = next(r for r in metrics if r["seed"] == "mean" and r["method"] == "Move")
    assert_allclose(mean["tar_1000"], 0.603)
    assert_allclose(
        [mean["tar_1000_ci95_low"], mean["tar_1000_ci95_high"]],
        np.quantile(0.603 + noise, [0.025, 0.975]),
    )
    rows = {
        r["seed"]: r
        for r in contrasts
        if (r["method"], r["control"], r["metric"]) == ("Move", "A0", "tar_1000")
    }
    assert_allclose(
        [rows["mean"][k] for k in ("delta", "ci95_low", "ci95_high")], 0.003
    )
    assert [
        rows["mean"][k] for k in ("positive_seeds", "zero_seeds", "negative_seeds")
    ] == [3, 0, 1]
    assert rows[42]["ci95_low"] < 0
    assert [r["control"] for r in decisions] == ["A0", "Cut", "U"]
    assert [r["status"] for r in decisions] == ["pass"] * 3


@pytest.mark.parametrize("failure", ["gain", "lower", "signs", "roc"])
def test_each_primary_rule_stops_the_sequence_but_not_reporting(failure):
    results = _results()
    for k, seed in enumerate(report.SEEDS):
        base = results[seed, "A0"]
        if failure == "gain":
            base["tar_1000"][0] += 0.0001
        elif failure == "lower":
            base["tar_1000"][1:] += 0.003
        elif failure == "signs":
            base["tar_1000"][0] += 0.003 if k < 2 else -0.003
        else:
            base["roc_1000"][0] += 0.0005
    _, contrasts, decisions = report.summaries(results)
    assert [r["status"] for r in decisions] == ["fail", "stopped", "stopped"]
    assert len(contrasts) == 315
    assert (
        sum(
            not decisions[0][key]
            for key in (
                "gain_at_least_0_003",
                "positive_lower_bound",
                "at_least_three_positive",
                "positive_roc_gain",
            )
        )
        == 1
    )


def test_cut_failure_keeps_primary_and_stops_u():
    results = _results()
    for seed in report.SEEDS:
        results[seed, "Cut"]["tar_1000"][0] += 0.002
    _, _, decisions = report.summaries(results)
    assert [r["status"] for r in decisions] == ["pass", "fail", "stopped"]


def test_reject_missing_or_unpaired_results():
    results = _results(4)
    method = results[42, "U"]
    method["log_tar"][1] = np.nan
    with pytest.raises(ValueError):
        report.summaries(results)
    method["log_tar"] = np.zeros(4)
    with pytest.raises(ValueError):
        report.summaries(results)
    del method["log_tar"]
    with pytest.raises(ValueError):
        report.summaries(results)
    del results[42, "U"]
    with pytest.raises(ValueError):
        report.summaries(results)


def test_cli_complete_grid_streams_synthetic_exports(tmp_path, monkeypatch):
    root, out = tmp_path / "synthetic", tmp_path / "report"
    shape = (8, 10, 6)
    monkeypatch.setattr(report, "SHAPE", shape)
    rng = np.random.default_rng(301)
    for seed, arm in product(report.SEEDS, report.ARMS):
        folder = root / f"seed-{seed}"
        folder.mkdir(parents=True, exist_ok=True)
        x = rng.normal(size=(2, *shape))
        val, test = x / np.linalg.norm(x, axis=-1, keepdims=True)
        np.savez(folder / f"{arm}.npz", val=val, test=test)
    verify = report.image_verify.summarize
    refs = []

    def check(val, test, *, reps, seed, views):
        assert views == 10
        assert reps == 5 and seed == 7811
        assert all(ref() is None for ref in refs)
        refs.extend([weakref.ref(val), weakref.ref(test)])
        return verify(val, test, reps=reps, seed=seed)

    monkeypatch.setattr(report.image_verify, "summarize", check)
    monkeypatch.setattr(
        sys,
        "argv",
        ["image_report", "--root", str(root), "--out", str(out), "--reps", "5"],
    )
    report.main()
    assert len(refs) == 40
    assert {p.name for p in out.iterdir()} == {
        "metrics.csv",
        "contrasts.csv",
        "decisions.csv",
    }
    for file, size in (("metrics", 25), ("contrasts", 315), ("decisions", 3)):
        with (out / f"{file}.csv").open(newline="") as stream:
            rows = list(csv.DictReader(stream))
        assert len(rows) == size
        if file == "decisions":
            assert {row["status"] for row in rows} == {"exploratory"}
    with pytest.raises(FileExistsError):
        report.run(root, out)


def test_preflight_before_scoring_and_reject_wrong_inventory(tmp_path):
    out = tmp_path / "out"
    with pytest.raises(FileNotFoundError):
        report.run(tmp_path, out)
    assert not out.exists()
    small = np.ones((3, 10, 1))
    path = tmp_path / "invalid.npz"
    np.savez(path, val=small, test=small)
    with pytest.raises(ValueError, match="shape"):
        report._score(path, 2)
    np.savez(path, val=small, test=small, extra=small)
    with pytest.raises(ValueError, match="only val and test"):
        report._score(path, 2)
