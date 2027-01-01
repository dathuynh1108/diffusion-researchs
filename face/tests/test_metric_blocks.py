"""Synthetic checks of the paired filename-block diagnostic."""

import csv

import numpy as np
import pytest
from numpy.testing import assert_allclose, assert_array_equal

from face.reviews.teacher_study.analysis.compact_head import CompactHead
from face.studies import image_report, image_verify, metric_blocks, metric_study


def _sample():
    rng = np.random.default_rng(93)

    def panel(n):
        z = rng.normal(size=(n, 10, 16)) + rng.normal(size=(n, 1, 16))
        return z / np.linalg.norm(z, axis=-1, keepdims=True)

    blocks = np.repeat(np.arange(4), [3, 3, 2, 2])
    labels = np.stack([rng.permutation(blocks) for _ in range(9)])
    i, j = np.triu_indices(10, 1)
    return panel(16), panel(9), labels[:, i] == labels[:, j]


def test_exact_overall_and_each_stratum_against_resampled_pairs():
    val, test, same = _sample()
    options = {"reps": 23, "seed": 136}
    rates = metric_blocks.measure(val, test, same, **options)
    reference = image_verify.summarize(val, test, **options)
    assert rates.shape == (3, 24)
    assert_array_equal(rates[2], reference["tar_1000"])
    assert np.ptp(reference["threshold_1000"]) > 0
    _, weights = image_verify._draws(len(val), len(test), views=10, **options)
    i, j = np.triu_indices(10, 1)
    positive = (test[:, i] * test[:, j]).sum(axis=2)
    for r, cut in enumerate(reference["threshold_1000"]):
        owners = np.repeat(np.arange(len(test)), weights[r])
        hits = positive[owners] > cut
        mask = same[owners]
        assert_array_equal(
            rates[:, r], [hits[mask].mean(), hits[~mask].mean(), hits.mean()]
        )
    assert_allclose(8 * rates[0] + 37 * rates[1], 45 * rates[2])


def test_ties_at_cut_are_rejected_even_with_repeated_owners():
    val = np.eye(4)[:, None, :].repeat(10, axis=1)
    test = val.copy()
    test[:, :5] = np.roll(val[:, :5], 1, axis=0)
    i, j = np.triu_indices(10, 1)
    same = np.tile((i < 5) == (j < 5), (len(test), 1))
    rates = metric_blocks.measure(val, test, same, reps=15)
    assert_array_equal(rates[0], np.ones(16))
    assert_array_equal(rates[1], np.zeros(16))
    assert_array_equal(rates[2], np.full(16, 20 / 45))


def test_reject_invalid_mask_and_score_inputs():
    val, test, same = _sample()
    for mask in (
        same[:-1],
        same[:, :-1],
        same.astype(int),
        np.ones_like(same),
        np.zeros_like(same),
    ):
        with pytest.raises(ValueError):
            metric_blocks.measure(val, test, mask, reps=1)
    with pytest.raises(ValueError):
        metric_blocks.measure(val, test, same, reps=-1)
    with pytest.raises(ValueError):
        metric_blocks.measure(np.pad(val, ((0, 0), (0, 0), (0, 1))), test, same, reps=1)


def test_interaction_is_computed_within_paired_draw_before_percentiles():
    scores = {}
    same = np.array([0.01, 0.03, -0.01, -0.03, 0.02])
    cross = np.array([0.04, 0.05, -0.04, -0.02, 0.02])
    common = np.array([0.1, -0.1, 0.0, -0.03, 0.05])
    for seed in image_report.SEEDS:
        base = np.full((3, len(same)), 0.65) + common
        scores["raw", seed] = base
        scores["wccn", seed] = base + 0.025
        tied = cross + (-1) ** seed * common
        scores["graph", seed] = base + np.stack(
            [same, tied, (8 * same + 37 * tied) / 45]
        )
    rows = {
        (r["right"], r["metric"]): r for r in metric_blocks._contrasts("fresh", scores)
    }
    assert len(rows) == 8
    for key in ("raw", "wccn"):
        interaction = rows[key, "cross_minus_same"]
        assert_allclose(interaction["mean"], 0.03)
        assert interaction["positive_seeds"] == 2
        assert_allclose(
            [interaction["lo"], interaction["hi"]],
            np.quantile((cross - same)[1:], (0.025, 0.975)),
        )
    assert_allclose(rows["wccn", "same"]["mean"], -0.015)
    assert_allclose(rows["raw", "overall"]["mean"], (8 * 0.01 + 37 * 0.04) / 45)


def test_run_checks_counts_before_writing_csv(tmp_path, monkeypatch):
    val = np.eye(4)[:, None, :].repeat(10, axis=1)
    monkeypatch.setattr(metric_study, "_source", lambda *args: (None, None))
    monkeypatch.setattr(metric_study, "_load", lambda *args: (val, val))
    measure = metric_blocks.measure
    monkeypatch.setattr(metric_blocks, "measure", lambda *args: measure(*args, reps=4))
    head = CompactHead(np.eye(4), np.zeros(4))
    for panel, dirname in metric_blocks.PANELS.items():
        root = tmp_path / panel
        counts = []
        for i in range(4):
            d = tmp_path / dirname / "test" / str(i)
            d.mkdir(parents=True)
            for number in (0, 1, 2, 18, 19, 20, 36, 37, 54, 55):
                (d / f"{number}.png").touch()
        for seed in image_report.SEEDS:
            heads = root / "heads" / f"seed-{seed}"
            heads.mkdir(parents=True)
            for method in ("raw", "graph", "wccn"):
                if method != "raw":
                    head.save(heads / f"{method}.npz")
                counts.append(
                    {
                        "method": method,
                        "seed": seed,
                        "same": 32,
                        "same_hits": 32,
                        "cross": 148,
                        "cross_hits": 148,
                    }
                )
        metric_study._save(root / "blocks.csv", counts)

    out = tmp_path / "interaction.csv"
    metric_blocks.run(*([tmp_path] * 5), out)
    with out.open(newline="") as stream:
        rows = list(csv.DictReader(stream))
    assert len(rows) == 16
    assert {r["panel"] for r in rows} == {"fresh", "main"}
    assert all(float(r["mean"]) == 0 for r in rows)

    source = tmp_path / "fresh" / "blocks.csv"
    source.write_text(source.read_text().replace("32,32,148", "32,31,148", 1))
    bad = tmp_path / "invalid.csv"
    with pytest.raises(ArithmeticError, match="Block counts"):
        metric_blocks.run(*([tmp_path] * 5), bad)
    assert not bad.exists()
