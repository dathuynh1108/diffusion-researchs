"""Weighted, strict verification and the conditional mixture decision."""

import numpy as np
import pytest
from numpy.testing import assert_allclose

from face.studies import balanced_neighbors as bn
from face.studies import balanced_scores as bs
from face.studies import balanced_study, camera_controls, image_verify, metric_head


@pytest.mark.parametrize("tied", [True, False])
def test_repeated_owners_and_transferred_cuts(tied):
    rng = np.random.default_rng(615)
    if tied:
        x = rng.choice([-0.25, 0.25], size=(18, 8, 16))
    else:
        x = rng.normal(size=(18, 8, 16)) + rng.normal(size=(18, 1, 16))
        x /= np.linalg.norm(x, axis=-1, keepdims=True)
    weights, _ = image_verify._draws(len(x), len(x), 8, 30, 8)
    ref = bs.measure(x, weights)
    cuts = np.linspace(-0.3, 1.0, len(weights))
    test = bs.measure(x, weights, cuts)
    scores = x.reshape(-1, 16) @ x.reshape(-1, 16).T
    for r, w in enumerate(weights):
        people = np.repeat(np.arange(len(x)), w)
        idx = (8 * people[:, None] + np.arange(8)).ravel()
        imp = np.repeat(people, 8)
        neg = np.sort(
            scores[np.ix_(idx, idx)][np.triu(imp[:, None] != imp[None, :], 1)]
        )[::-1]
        assert_allclose(ref["threshold"][r], neg[len(neg) // 1000], atol=1e-12)
        assert_allclose(test["fmr"][r], np.mean(neg > cuts[r]))
        for g, mask in enumerate((bs.SAME, ~bs.SAME)):
            pos = scores[
                8 * people[:, None] + bs.LEFT[mask],
                8 * people[:, None] + bs.RIGHT[mask],
            ]
            assert_allclose(test["tar"][g, r], np.mean(pos > cuts[r]))
            ranks = np.searchsorted(-neg, -pos, side="right") / len(neg)
            area = -np.log10(np.clip(1000 * ranks, 0.1, 1)).mean()
            assert_allclose(test["log"][g, r], area, atol=1e-12)


def test_mix_and_presence_of_a_crossing():
    for mask in (bs.SAME, ~bs.SAME):
        assert len(set(np.bincount(np.r_[bs.LEFT[mask], bs.RIGHT[mask]]))) == 1
    assert_allclose(bs.mix([0, 1], bs.CROSS_FRACTION), 24 / 28)
    assert_allclose(bs.crossing([-1, 3], 0.5), (0.25, 0.125, 0.375))
    assert_allclose(bs.crossing([3, -1], 0.5), (0.75, 0.625, 0.875))
    assert bs.crossing([1, 3], 0.5) == ("", "", "")
    assert bs.crossing([0, 0], 0.5) == ("", 0, 1)
    assert bs.crossing([1, 1], 0.5) == ("", "", "")
    with pytest.raises(ValueError):
        bs.mix([1, 2], 1.5)


def test_selection_uses_validation_only():
    a = np.tile([[-0.1], [0.4]], (1, 4))
    predictions = list(balanced_study._predictions(a, -a))
    assert [p["select"] for p in predictions] == ["wccn", *["graph"] * 5]
    assert_allclose(
        [p["loss"] for p in predictions],
        [abs(bs.mix(a[:, 0], p)) for p in balanced_study.MIXES],
    )
    assert bn._select(dict.fromkeys(bn.SIZES, (0.7, 0.5))) == 1


def test_uniform_neighborhood_recovers_the_scatter_baselines():
    x = np.random.default_rng(211).normal(size=(7, 32, 12))
    x /= np.linalg.norm(x, axis=2, keepdims=True)
    fixed = metric_head.fit([x], width=6)
    controls = camera_controls.controls(x, fixed["pca"])
    candidates = bn.candidates(x, fixed["pca"])
    assert_allclose(candidates[7].matrix, controls["knn"].matrix, atol=1e-7)
    assert_allclose(candidates[31].matrix, fixed["wccn"].matrix, atol=1e-7)
    for k in (0, 32):
        with pytest.raises(ValueError):
            camera_controls._knn(x, k)
