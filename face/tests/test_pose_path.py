"""Check rotation ordering and the distinction between local FAR and global rank."""

from itertools import permutations

import numpy as np
import pytest

from face.studies.pose_path import (
    NAMES,
    PATHS,
    TEST,
    VIEWS,
    compare,
    fold_scores,
    geometry,
    matrices,
)


def test_expected_length_matches_every_permutation():
    angles = np.array([0.0, 0.3, 0.8, 1.1, 1.3])
    z = np.stack([np.cos(angles), np.sin(angles)], axis=1)[None]
    lengths = [abs(np.diff(order)).sum() for order in permutations(angles)]
    stats, rows = geometry(z, angles[None])
    assert len(rows) == 10 and stats["shorter"] == stats["fully_ordered"] == 1
    assert stats["arc_length"] == pytest.approx(min(lengths))
    assert stats["permutation_expectation"] == pytest.approx(np.mean(lengths))
    assert len(PATHS) == 12 and PATHS[0] == (0, 1, 2, 3)


def test_held_views_and_exact_spherical_interpolation():
    assert set(TEST).isdisjoint(VIEWS)
    theta = np.arange(10) * 0.2
    z = np.zeros((2, 10, 4))
    z[0, :, :2] = z[1, :, 2:] = np.stack([np.cos(theta), np.sin(theta)], axis=1)
    scores = matrices(z)
    for name in ("known_index", NAMES[0], "all_arcs"):
        np.testing.assert_allclose(scores[name][0, :, 0], 1, atol=1e-12)
        np.testing.assert_allclose(scores[name][0, :, 1], 0, atol=1e-12)
    assert np.all(scores["best"][0, :, 0] < 1)


def test_fold_masks_exclude_self_and_cross_fold_rivals_from_far():
    x = np.full((4, 2, 4), 0.1)
    x[np.arange(4), :, np.arange(4)] = 0.8
    x[0, 0, 1] = 1.0  # Global top rival outside fold
    x[2, 1, 0] = 0.9  # Within-fold impostor
    folds = np.array([[2, 0], [1, 3]])
    genuine, negative = fold_scores(x, folds[0])
    np.testing.assert_array_equal(genuine, [0.8] * 4)
    np.testing.assert_array_equal(np.sort(negative), [0.1] * 3 + [0.9])
    stats, rows, _ = compare(x, folds)
    assert stats["rank1"] == 6 / 8 and stats["far"] == 1 / 8
    assert rows[0]["true_accepts"] == 4 and rows[1]["true_accepts"] == 0
