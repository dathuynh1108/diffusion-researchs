"""Camera transfer checks with toy directions and precomputed orthogonal maps."""

import numpy as np
import pytest

from face.reviews.teacher_study.analysis.compact_head import CompactHead
from face.studies import camera_scores
from face.studies import quality_muct as study


def toy(seed):
    rng = np.random.default_rng(seed)
    x = rng.normal(size=(28, 2, 5, 16)) + rng.normal(size=(28, 1, 1, 16))
    return x / np.linalg.norm(x, axis=-1, keepdims=True)


def original(x, reps):
    _, groups = camera_scores.evaluate(*camera_scores.split(x), reps=reps)
    return np.array(
        [[groups[s][k] for k in study.METRICS] for s in camera_scores.STRATA]
    )


def test_unit_and_scaled_unclipped_replay_every_paired_draw():
    x = toy(641)
    expected = original(x, 17)
    draws = camera_scores._draws(14, 14, 17, 7843, 5)
    np.testing.assert_allclose(study._evaluate(x, draws), expected)
    # A constant positive scale changes all thresholds equally. Clipping would
    # destroy this invariance at the large positive scores.
    z = 3 * x
    assert study._dot(z).max() > 1
    np.testing.assert_allclose(study._evaluate(z, draws, inverse=True), expected)
    with pytest.raises(ValueError, match="unit"):
        study._evaluate(z, draws)


def test_nonunit_scores_keep_order_and_both_norm_factors():
    x = toy(258) * np.linspace(1, 2, 10).reshape(1, 2, 5, 1)
    expected = np.einsum("nad,mbd->nmab", x[:, 0], x[:, 1]).reshape(len(x), len(x), 25)
    np.testing.assert_allclose(study._dot(x), expected, atol=1e-14)
    x[0] = np.nan
    with pytest.raises(ValueError, match="finite"):
        study._dot(x)


def test_frozen_maps_and_single_seed_average(tmp_path, monkeypatch):
    folder = tmp_path / "quality/maps"
    folder.mkdir(parents=True)
    maps = np.stack([np.eye(16)] * 4)
    for key in (
        "raw",
        "graph",
        "both",
        "centroids",
        "anchor43",
        "anchor44",
        "anchor45",
    ):
        np.save(folder / f"{key}.npy", maps)

    def head(root, seed, key):
        assert root == tmp_path and seed in (42, 43, 44, 45)
        scale = np.linspace(0.2 if key == "both" else 0.6, 1, 16)
        return CompactHead(np.diag(scale), np.zeros(16))

    monkeypatch.setattr(study.quality_study, "head", head)
    xs = [toy(seed) for seed in study.image_train.SEEDS]
    reps = 17
    results = study._measure(tmp_path, xs, reps=reps)
    assert set(results) == {
        "single_raw",
        "single_graph",
        "single_both",
        *study.ENSEMBLES,
    }
    for key in ("raw", "graph", "both"):
        z = [
            x if key == "raw" else head(tmp_path, s, key).encode(x)
            for s, x in zip(study.image_train.SEEDS, xs, strict=True)
        ]
        expected = np.mean([original(x, reps) for x in z], axis=0)
        np.testing.assert_allclose(results["single_" + key], expected)
    np.testing.assert_allclose(
        results["raw_mean"], original(np.concatenate(xs, axis=-1) / 2, reps)
    )
    c = np.mean(xs, axis=0)
    np.testing.assert_allclose(
        results["raw"], original(c / np.linalg.norm(c, axis=-1, keepdims=True), reps)
    )
    draws = camera_scores._draws(14, 14, reps, 7843, 5)
    for method, prefix in (("raw", "raw_"), ("graph", "")):
        z = [
            x if method == "raw" else head(tmp_path, s, method).encode(x).astype(float)
            for s, x in zip(study.image_train.SEEDS, xs, strict=True)
        ]
        z = [x / np.linalg.norm(x, axis=-1, keepdims=True) for x in z]
        center = np.mean(z, axis=0)
        agreement = np.linalg.norm(center, axis=-1, keepdims=True)
        for label, formula in (
            ("inverse", center / agreement**2),
            ("mean_over_r", np.concatenate(z, axis=-1) / (2 * agreement)),
        ):
            expected = study._evaluate(formula, draws, inverse=True)
            np.testing.assert_allclose(results[prefix + label], expected)
    assert {("inverse", "raw_inverse"), ("inverse", "mean_over_r")} <= set(study.PAIRS)
    effect = results["graph"][2] - results["graph_mean"][2]
    row = study._summary(effect)
    for i, metric in enumerate(study.METRICS):
        assert row[metric] == effect[i, 0]
        np.testing.assert_allclose(
            [row[metric + "_low"], row[metric + "_high"]],
            np.quantile(effect[i, 1:], [0.025, 0.975]),
        )
