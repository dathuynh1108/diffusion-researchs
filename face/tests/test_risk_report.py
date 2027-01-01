"""Independent aggregation tests for paired, cluster-resampled diagnostics."""

import csv

import numpy as np
import pytest

from face.studies import risk_report as report


def test_paired_block_draws():
    counts = report.weights(64, 19)
    assert counts.shape == (20, 64)
    assert np.all(counts[0] == 1)
    assert np.all(counts.sum(1) == 64)
    np.testing.assert_array_equal(counts, np.repeat(counts[:, ::16], 16, axis=1))
    with pytest.raises(ValueError):
        report.weights(37, 3)


def test_benefit_includes_new_errors_and_shared_blocks():
    mask = np.tile(np.arange(32) < 8, (2, 1))
    mask[:, 16:24] = True
    a3 = np.zeros_like(mask)
    a3[:, [0, 1, 2, 3, 4, 24, 25, 26]] = True
    a5 = np.zeros_like(mask)
    a5[:, [2, 9, 17]] = True
    draws = np.repeat([[1.0, 1.0], [2.0, 0.0], [0.0, 2.0]], 16, axis=1)
    labels = {"A0": a3, "A3": a3, "A5v2": a5}
    result, rows = report._benefit(
        labels, {"raw_high": mask, "residual_high": mask}, draws
    )
    assert len(rows) == 8
    assert rows[0]["pairs"] == 32 and rows[0]["fixed"] == 8 and rows[0]["lost"] == 2
    for j, weights in enumerate(draws):
        effect = a3.astype(float) - a5
        top = np.average(effect[mask], weights=np.tile(weights, (2, 1))[mask])
        rest = np.average(effect[~mask], weights=np.tile(weights, (2, 1))[~mask])
        assert result["residual_vs_A3_interaction"][j] == pytest.approx(top - rest)
        assert result["residual_vs_A3_high"][j] == pytest.approx(top)


def test_end_to_end_ranking_and_fold_composition(tmp_path, monkeypatch):
    blocks = 4
    rng = np.random.default_rng(18)
    cal = rng.normal(size=(10, 16 * blocks, 9))
    test = rng.normal(size=cal.shape)
    y = np.tile(np.arange(16 * blocks) % 2 == 1, (10, 1))
    # Balance the rejection label in each block for every possible draw.
    for row in y:
        for group in row.reshape(blocks, 16):
            rng.shuffle(group)
    labels = {
        "val": {"A0": rng.random(y.shape) < 0.4},
        "test": {"A0": y, "A3": y, "A5v2": ~y},
    }
    test[..., 0] = y
    test[..., -1] = 1 - y.astype(float)
    estimates, counts = report.estimate(cal, test, labels, report.weights(64, 13))
    np.testing.assert_allclose(estimates["auc_spread"], 1)
    np.testing.assert_allclose(estimates["auc_kl"], 0)
    np.testing.assert_allclose(estimates["auc_kl_minus_spread"], -1)
    assert all(r["fixed"] + r["lost"] == r["pairs"] for r in counts)
    monkeypatch.setattr(report, "SEEDS", (42, 43))
    first = np.array([0.5, 0.1, 0.8])
    rows = list(report.summaries({42: {"effect": first}, 43: {"effect": -first}}))
    assert rows[-1]["seed"] == "mean"
    assert rows[-1]["value"] == rows[-1]["ci95_low"] == rows[-1]["ci95_high"] == 0
    report._save(tmp_path / "means.csv", rows)
    with (tmp_path / "means.csv").open() as stream:
        assert len(list(csv.DictReader(stream))) == 3
