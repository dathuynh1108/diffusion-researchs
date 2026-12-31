"""Counterfactual pairs, full-state scores and directional decision counts."""

import numpy as np
import pytest

from face.studies.distance_decisions import (
    METHODS,
    decisions,
    galleries,
    metrics,
    scores,
    transitions,
)
from face.studies.distance_study import scores as full_grid


def test_gallery_replacements_share_exactly_the_prescribed_slots():
    ids = np.random.default_rng(3).permutation(160)
    pools = galleries(ids)
    np.testing.assert_array_equal(pools["half"], np.r_[ids[:40], ids[120:]])
    np.testing.assert_array_equal(pools["opposite"], np.r_[ids[40:80], ids[120:]])
    np.testing.assert_array_equal(pools["placebo"], np.r_[ids[:40], ids[80:120]])


def test_selected_scores_equal_full_grid_before_restricting_pairs():
    z = np.random.default_rng(229).standard_normal((30, 16))
    z /= np.linalg.norm(z, axis=1, keepdims=True)
    q, r = z[:12], z[12:]
    values = scores(q, r, k=8)
    expected = full_grid(q, r, k=8)
    assert set(METHODS) == set(values)
    for key in METHODS:
        np.testing.assert_allclose(values[key], expected[key], atol=1e-12)
    assert not np.allclose(scores(q[:6], r, k=8)["dd2_a1"], values["dd2_a1"][:6, :6])


def test_routing_uses_both_endpoints_and_falls_back_on_same_pair():
    values = {name: np.zeros((6, 6)) for name in METHODS}
    values["cosine"][0, 3] = 1
    values["centroid"][0, 1:3] = 0.5
    passed = np.array([True, True, False, False, True, True])
    result = decisions(values, passed, dict.fromkeys(METHODS, 0.5), 4)
    assert result["centroid", "raw"][0].tolist() == [False, True, True, False]
    assert result["centroid", "gated"][0].tolist() == [False, True, False, True]
    np.testing.assert_array_equal(result["cosine", "raw"], result["cosine", "gated"])


def test_unchanged_net_can_hide_two_opposite_genuine_flips():
    before = np.eye(4, dtype=bool)
    after = np.zeros_like(before)
    before[[0, 2, 0, 0, 3], [1, 3, 2, 3, 0]] = True
    after[[0, 1, 3, 2], [1, 0, 0, 0]] = True
    row = metrics(transitions(before, after, np.array([0, 0, 1, 1])))
    assert row["genuine"] == 4 and row["impostor"] == 8
    assert row["genuine_gained"] == row["genuine_lost"] == 1
    assert row["genuine_unchanged"] == 2 and row["genuine_flip_rate"] == 0.5
    assert row["tar_delta"] == 0
    assert row["impostor_net"] == -1 and row["impostor_unchanged"] == 5
    assert row["impostor_flip_rate"] == 3 / 8
    assert row["far_after"] == 0.25 and row["far_delta"] == pytest.approx(-1 / 8)
