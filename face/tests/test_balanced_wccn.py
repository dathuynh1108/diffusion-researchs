"""Synthetic checks of fixed PCA axes, validation selection and paired effects."""

import csv

import numpy as np
import pytest
from numpy.testing import assert_allclose, assert_array_equal

from face.studies import balanced_wccn as study
from face.studies import metric_head


def test_grid_matches_direct_metric_and_whitening_limit():
    x = np.random.default_rng(21).normal(size=(65, 8, 12))
    x /= np.linalg.norm(x, axis=-1, keepdims=True)
    baseline = metric_head.fit([x], width=5)
    pca = baseline["pca"]
    heads = study.candidates(x, pca)
    assert tuple(heads) == (0, 0.01, 0.03, 0.1, 0.3, 1, 3, 10, np.inf)
    assert heads[0] is pca
    assert_allclose(heads[0.1].matrix, baseline["wccn"].matrix, atol=1e-7)
    rows = (x - x.mean(axis=1, keepdims=True)).reshape(-1, 12)
    w = rows.T @ rows / np.sum(rows**2)
    axes = pca.matrix.astype(float)
    projected = axes.T @ w @ axes
    for alpha, head in heads.items():
        assert_array_equal(head.offset, pca.offset)
        matrix = head.matrix.astype(float)
        metric = projected if np.isinf(alpha) else np.eye(5) + alpha * 12 * projected
        expected = axes @ np.linalg.inv(metric) @ axes.T
        assert_allclose(matrix @ matrix.T, expected, atol=1e-6, rtol=1e-6)
    white = heads[np.inf].matrix.astype(float)
    assert_allclose(white.T @ w @ white, np.eye(5), atol=1e-7)


def test_selection_uses_common_mean_and_lower_alpha_on_tie():
    scores = np.zeros((4, len(study.ALPHAS), 3))
    scores[:, 0, :2] = 1
    scores[0, -1, 2] = 1
    scores[:, 2:4, 2] = 0.75
    assert study._select(scores) == 0.03
    scores[:, -1, 2] = 1
    assert study._select(scores) == np.inf


def test_validation_rejects_wrong_replay_before_test(tmp_path, monkeypatch):
    (tmp_path / "mixture").mkdir()
    with (tmp_path / "mixture" / "points.csv").open("w", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(["seed", "method", "split", "log_same", "log_cross", "log_all"])
        writer.writerow([42, "wccn", "val", 0.8, 0.8, 0.80002])

    def load(path, name):
        assert name == "val"
        return np.eye(2)

    monkeypatch.setattr(study, "_split", load)
    monkeypatch.setattr(study.bs, "measure", lambda x, w: {"log": np.full((2, 1), 0.8)})
    head = study.CompactHead(np.eye(2), np.zeros(2))
    inputs = {42: (None, dict.fromkeys(study.ALPHAS, head))}
    with pytest.raises(ArithmeticError, match="replay"):
        study._validate(inputs, tmp_path, np.ones((1, 1)))


def test_all_pairs_mix_and_percentiles_after_paired_seed_average():
    rng = np.random.default_rng(122)
    graph = rng.random((4, 2, 1001))
    wccn = rng.random(graph.shape)
    rows = list(study._compare(graph, wccn, 0.3))
    assert [r["stratum"] for r in rows] == ["all", "same", "cross"]
    d = graph - wccn
    for row, values in zip(
        rows, ((4 * d[:, 0] + 24 * d[:, 1]) / 28, d[:, 0], d[:, 1]), strict=True
    ):
        mean = values.mean(0)
        assert row["alpha"] == 0.3 and row["reps"] == 1000
        assert row["positive"] == (values[:, 0] > 0).sum()
        assert_allclose(row["delta"], mean[0])
        assert_allclose([row["lo"], row["hi"]], np.quantile(mean[1:], [0.025, 0.975]))
