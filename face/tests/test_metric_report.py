"""Synthetic tests of paired reporting for one owner panel."""

import numpy as np
import pytest
from numpy.testing import assert_allclose

from face.studies import image_report, metric_report


def _results():
    return {
        method: {
            seed: {key: np.full(6, 0.5) for key in image_report.METRICS}
            for seed in reversed(image_report.SEEDS)
        }
        for method in ("graph", "one", "raw")
    }


def test_seed_order_schema_and_point_differences():
    results = _results()
    gains = [0.01, -0.02, 0.0, 0.03]
    for seed, gain in zip(image_report.SEEDS, gains, strict=True):
        scores = results["graph"][seed]
        scores["far_1000"][0] += gain
        scores["threshold_10000"][0] = (seed - 44) * 0.1
        scores["tar_10000"][1:] = 0.2
    metrics, differences = metric_report.summarize(results, [("graph", "raw")], [])
    assert len(metrics) == 15
    assert list(metrics[0]) == [
        "method",
        "seed",
        "log_tar",
        "tar_1000",
        "roc_1000",
        "far_1000",
        "tar_10000",
        "roc_10000",
        "far_10000",
        "threshold_1000",
        "threshold_10000",
    ]
    assert [r["seed"] for r in metrics[:5]] == [42, 43, 44, 45, "mean"]
    assert metrics[4]["method"] == "graph"
    assert_allclose(metrics[4]["far_1000"], 0.505)
    assert_allclose(metrics[4]["threshold_10000"], -0.05)
    assert metrics[4]["tar_10000"] == 0.5

    assert [r["metric"] for r in differences] == list(metrics[0])[2:-2]
    row = next(r for r in differences if r["metric"] == "far_1000")
    assert list(row) == [
        "left",
        "right",
        "metric",
        "mean",
        "lo",
        "hi",
        "sim_lo",
        "sim_hi",
        "positive_seeds",
        "min_seed",
        "max_seed",
    ]
    assert (row["left"], row["right"], row["positive_seeds"]) == ("graph", "raw", 2)
    assert_allclose(
        [row[k] for k in ("mean", "min_seed", "max_seed")], [0.005, -0.02, 0.03]
    )
    assert row["lo"] == row["hi"] == 0
    assert all(r["sim_lo"] == r["sim_hi"] == "" for r in differences)


def test_paired_percentiles_and_joint_centered_band_only_for_primary_log_tar():
    results = _results()
    primary = [("graph", "raw"), ("one", "raw")]
    contrasts = [*primary, ("graph", "one")]
    # First and second contrasts dominate different paired draws.
    a = np.array([0.02, 0.04, 0.02, 0.01, -0.02, 0.02])
    # Draw four would inflate the maximum to 0.07 if graph-one were included.
    b = np.array([-0.03, -0.03, -0.06, -0.03, 0.0, 0.02])
    common = np.array([0, -0.03, 0.05, 0.0, 0.05, 0.04])
    opposite = np.linspace(-0.1, 0.1, 6)
    for seed in image_report.SEEDS:
        for runs in results.values():
            runs[seed]["log_tar"] += common
        results["graph"][seed]["log_tar"] += a + (-1) ** seed * opposite
        results["one"][seed]["log_tar"] += b
        results["graph"][seed]["roc_1000"][1:] += 0.3

    _, differences = metric_report.summarize(results, contrasts, primary)
    assert len(differences) == 21
    radius = np.quantile([0.02, 0.03, 0.01, 0.04, 0.05], 0.95)
    for row in differences:
        pair = row["left"], row["right"]
        if row["metric"] != "log_tar" or pair not in primary:
            assert row["sim_lo"] == row["sim_hi"] == ""
            continue
        expected = a if pair == primary[0] else b
        assert_allclose(row["mean"], expected[0])
        assert_allclose(
            [row["lo"], row["hi"]], np.quantile(expected[1:], [0.025, 0.975])
        )
        assert_allclose(
            [row["sim_lo"], row["sim_hi"]], expected[0] + radius * np.array([-1, 1])
        )


def test_identical_arms_give_zero_width_and_no_positive_seeds():
    pair = [("raw", "one")]
    _, rows = metric_report.summarize(_results(), pair, pair)
    assert all(
        r["mean"] == r["lo"] == r["hi"] == r["positive_seeds"] == 0 for r in rows
    )
    assert rows[0]["sim_lo"] == rows[0]["sim_hi"] == 0


def test_reject_missing_or_invalid_and_unpaired_results():
    results = _results()
    for value in (np.ones((6, 1)), np.ones(5), np.full(6, np.nan), np.full(6, np.inf)):
        results["one"][45]["roc_1000"] = value
        with pytest.raises(ValueError):
            metric_report.summarize(results, [], [])
    for size in (1, 7):
        results["one"][45] = {k: np.ones(size) for k in image_report.METRICS}
        with pytest.raises(ValueError):
            metric_report.summarize(results, [], [])
    del results["one"][45]["threshold_10000"]
    with pytest.raises(ValueError, match="metrics"):
        metric_report.summarize(results, [], [])
    del results["one"][45]
    with pytest.raises(ValueError, match="seeds"):
        metric_report.summarize(results, [], [])


def test_multiplicity_family_requires_reported_contrasts_and_known_methods():
    with pytest.raises(ValueError, match="subset"):
        metric_report.summarize(_results(), [("one", "graph")], [("graph", "one")])
    with pytest.raises(ValueError, match="Unknown"):
        metric_report.summarize(_results(), [("one", "missing")], [])
