"""Synthetic MUCT slot enumeration, paired bootstrap and calibration checks."""

from itertools import chain, combinations

import numpy as np
import pytest

from face.studies import camera_scores
from face.studies import channel_conditions as conditions
from face.studies import channel_transfer as transfer
from face.studies.quality_alignment import _unit


def test_45_disjoint_genuine_pairs_and_deterministic_impostor_orientation():
    x = _unit(np.random.default_rng(84).normal(size=(8, 10, 12)))
    matrices = dict(conditions.scores(x))
    slots = {
        "light": [(a, a + 5) for a in range(5)],
        "camera": [
            pair for side in (range(5), range(5, 10)) for pair in combinations(side, 2)
        ],
        "both": [(a, b) for a in range(5) for b in range(5, 10) if a + 5 != b],
    }
    assert sorted(chain.from_iterable(slots.values())) == list(
        combinations(range(10), 2)
    )
    for name, attempts in slots.items():
        direct = np.stack([x[:, a] @ x[:, b].T for a, b in attempts], axis=2)
        np.testing.assert_allclose(matrices[name], direct, atol=1e-14)
    np.testing.assert_array_equal(
        matrices["locked"], transfer.pairs(x, np.ones((5, 5), bool))
    )


def test_paired_owner_ranks_and_common_threshold():
    rng = np.random.default_rng(473)
    x = _unit(rng.normal(size=(20, 1, 9)) + rng.normal(size=(20, 10, 9)))
    weights = camera_scores._draws(10, 20, 4, 8103, 5)[1]
    matrices = dict(conditions.scores(x))
    threshold, strict = 0.53, 0.67
    measured = {
        k: transfer.measure(scores, weights, threshold, strict)
        for k, scores in matrices.items()
    }
    # At the common cutoff, the 25-pair protocol decomposes exactly for every draw.
    for key in ("tar", "fmr", "tar_strict", "fmr_strict"):
        index = transfer.MEASURES.index(key)
        np.testing.assert_allclose(
            measured["locked"][index],
            (measured["light"][index] + 4 * measured["both"][index]) / 5,
        )
    for name in conditions.CONDITIONS:
        scores = matrices[name]
        i, j = np.where(~np.eye(len(x), dtype=bool))
        for t, w in enumerate(weights):
            g = np.repeat(
                scores[np.arange(len(x)), np.arange(len(x))], w, axis=0
            ).ravel()
            imp = np.repeat(scores[i, j], w[i] * w[j], axis=0).ravel()
            ranks = np.searchsorted(np.sort(-imp), -g, side="right")
            expected = -np.log10(np.clip(1000 * ranks / len(imp), 0.1, 1)).mean()
            assert measured[name][0, t] == pytest.approx(expected)
            assert measured[name][2, t] == pytest.approx((imp > threshold).mean())


def test_gain_intervals_subtract_matched_draws_before_quantiles():
    n = len(transfer.MEASURES)
    base = np.random.default_rng(50).normal(size=(n, 23))
    gains = {"light": base, "camera": base + 0.12, "both": base - 0.05}
    contrasts = conditions.interactions(gains)
    expected = {
        ("camera", "light"): 0.12,
        ("both", "light"): -0.05,
        ("both", "camera"): -0.17,
    }
    assert len(contrasts) == 3
    for row in contrasts:
        delta = expected[row["lhs"], row["rhs"]]
        for suffix in ("", "_low", "_high", "_sim_low", "_sim_high"):
            assert row["log_tar" + suffix] == pytest.approx(delta)


def test_changed_locked_threshold_rejected():
    with pytest.raises(AssertionError):
        conditions.verify({"cut": "0.25"}, {"cut": 0.24})
