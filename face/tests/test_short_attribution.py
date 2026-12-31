"""Verify paired contrasts and the separation of calibration from test ranking."""

import numpy as np
import pytest

from face.studies.short_attribution import ARMS, PAIRS, SEEDS, TARGETS, summaries


def dummy_panel():
    rng = np.random.default_rng(589)
    results = {}
    for m in ARMS:
        for seed in SEEDS:
            rates = rng.random((11, 2, 2))
            ranking = [{"tar": rng.random(), "false_accepts": v} for v in (12475, 1247)]
            results[m, seed] = rates, ranking
    return results


def test_short_study_uses_matched_draws_and_seeds():
    panel = dummy_panel()
    per_seed, comparisons = summaries(panel)
    assert len(per_seed) == len(ARMS) * len(SEEDS) * len(TARGETS)
    assert len(comparisons) == len(PAIRS) * len(TARGETS)
    assert all(r["epoch"] == 30 for r in per_seed)
    row = next(
        r
        for r in comparisons
        if r["method"] == "A3" and r["control"] == "A2" and r["target_far"] == 0.001
    )
    assert row["draws"] == 10
    for j, metric in enumerate(("tar", "far")):

        def change(i, column=j):
            return [
                panel["A3", s][0][i, 0, column] - panel["A2", s][0][i, 0, column] for s in SEEDS
            ]

        assert row[f"delta_{metric}"] == pytest.approx(np.mean(change(0)))
        assert row[f"delta_{metric}_43"] == pytest.approx(change(0)[1])
        # The observed panel is excluded from the bootstrap percentiles.
        delta = [np.mean(change(i)) for i in range(1, 11)]
        assert row[f"delta_{metric}_ci95_low"] == pytest.approx(np.percentile(delta, 2.5))
        assert row[f"delta_{metric}_ci95_high"] == pytest.approx(np.percentile(delta, 97.5))


def test_equal_budget_roc_does_not_change_calibrated_rates():
    panel = dummy_panel()
    for s in SEEDS:
        _, ranking = panel["A7", s]
        panel["A7", s] = panel["A1", s][0], ranking
        ranking[1]["tar"] = 0.9
        panel["A1", s][1][1]["tar"] = 0.8
    _, comparisons = summaries(panel)
    row = next(
        r
        for r in comparisons
        if r["method"] == "A7" and r["control"] == "A1" and r["target_far"] == 0.0001
    )
    assert row["delta_tar"] == row["delta_far"] == 0
    assert row["delta_tar_ci95_low"] == row["delta_tar_ci95_high"] == 0
    assert row["delta_budget_tar"] == pytest.approx(0.1)
    assert row["delta_budget_tar_44"] == pytest.approx(0.1)


def test_simultaneous_tar_bands_center_then_maximize_within_shared_draws():
    panel = dummy_panel()
    for (method, seed), (rates, _) in panel.items():
        # Keep random FAR values. Each model has its own fixed observed TAR.
        rates[:, :, 0] = 0.3 + int(method[1]) * 0.04
        if method == "A7":
            rates[1, 0, 0] += 0.15
            rates[1:, 1, 0] -= 0.03
        if method == "A1":
            rates[1, 0, 0] -= 0.10
        if method == "A3" and seed == 42:
            rates[2, 0, 0] -= 0.30
    # First FAR has maxima 0.25 (A7 minus A1), 0.10 (A3 after averaging
    # seeds), then eight zeros. The stricter FAR has a constant radius.
    expected = {0.001: np.quantile([0.25, 0.10] + [0.0] * 8, 0.95), 0.0001: 0.03}
    _, comparisons = summaries(panel)
    for r in comparisons:
        radius = expected[r["target_far"]]
        assert r["delta_tar_simultaneous95_low"] == pytest.approx(r["delta_tar"] - radius)
        assert r["delta_tar_simultaneous95_high"] == pytest.approx(r["delta_tar"] + radius)
