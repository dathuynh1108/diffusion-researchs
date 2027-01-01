"""Disjoint balanced cohorts and the positive-source simple effect."""

import numpy as np
import pytest
from numpy.testing import assert_allclose, assert_array_equal

from face.reviews.teacher_study.analysis.compact_head import CompactHead
from face.studies import (
    image_train,
    quality_loss,
    quality_study,
)
from face.studies import (
    quality_exposure as exposure,
)


def test_same_rank_draw_per_owner_and_block_across_seeds():
    n = 11
    slots = exposure.cohorts(n)
    assert slots.shape == (4, n, 8)
    assert_array_equal(slots, exposure.cohorts(n))
    rng = np.random.default_rng(7889)
    for owner in range(n):
        assert_array_equal(np.sort(slots[:, owner].ravel()), np.arange(32))
        for block in range(4):
            expected = rng.permutation(8).reshape(4, 2)
            assert_array_equal(slots[:, owner, block::4], 4 * expected + block)


def _unit(x):
    return x / np.linalg.norm(x, axis=-1, keepdims=True)


def test_positive_difficulty_and_frozen_negative_gradient():
    rng = np.random.default_rng(1313)
    n, d = 9, 7
    graph = CompactHead(np.eye(d), rng.normal(size=d) / 10)
    train = _unit(rng.normal(size=(n, 32, d)))
    extra = _unit(rng.normal(size=(n, 8, d)))
    indices = exposure.cohorts(n)
    arms = list(exposure.fit(graph, train, extra, indices))
    assert [k for k, *_ in arms] == ["extra", "seen1", "seen2", "seen3", "seen4"]
    negative = quality_loss.components(graph.encode(extra))[1]
    for i, (_, head, stats) in enumerate(arms):
        views = extra if not i else train[np.arange(n)[:, None], indices[i - 1]]
        z = graph.encode(views)
        pos = quality_loss.components(z)[0]
        expected = quality_loss.merge(graph, quality_loss.update(pos - negative))
        assert_allclose(head.matrix, expected.matrix, rtol=0, atol=1e-7)
        assert_array_equal(head.offset, graph.offset)
        a, b = np.triu_indices(8, 1)
        unit = _unit(z.astype(float))
        genuine = (unit[:, a] * unit[:, b]).sum(-1).ravel()
        assert stats["cosine_mean"] == pytest.approx(genuine.mean())
        assert stats["bottom20_mean"] == pytest.approx(
            np.sort(genuine)[: len(genuine) // 5].mean()
        )


def test_scores_use_calibration_only_for_transferred_rates(monkeypatch):
    rng = np.random.default_rng(83)
    val = _unit(rng.normal(size=(17, 5, 7)))
    test = _unit(rng.normal(size=(22, 5, 7)))
    head = CompactHead(np.eye(7), np.zeros(7))
    monkeypatch.setattr(quality_study, "panel_data", lambda *_: (val, test))
    (row,) = exposure.evaluate(None, 42, "fresh", {"extra": head})
    assert (row["seed"], row["panel"], row["positive"]) == (42, "fresh", "extra")
    expected = exposure.image_verify.summarize(
        head.encode(val), head.encode(test), reps=0, views=5
    )
    for key, values in expected.items():
        assert row[key] == values[0]


def test_effects_average_paired_differences_not_positive_only():
    rows = []
    for panel in quality_study.RNG:
        for seed, delta in zip(
            image_train.SEEDS, [0.02, 0.01, -0.03, 0.04], strict=True
        ):
            rows.append(
                {
                    "panel": panel,
                    "seed": seed,
                    "positive": "extra",
                    "log_tar": 0.75 + delta,
                }
            )
            for k in range(1, 5):
                rows.append(
                    {
                        "panel": panel,
                        "seed": seed,
                        "positive": f"seen{k}",
                        "log_tar": 0.75,
                    }
                )
    effects = list(exposure.effects(rows[::-1]))
    assert len(effects) == 12
    for row in effects:
        assert row["extra_minus_seen"] == pytest.approx(0.01)
        assert row["positive_seeds"] == 3
