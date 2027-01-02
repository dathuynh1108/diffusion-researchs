"""Independent checks of the centering diagnostics and label exclusions."""

import numpy as np
import pytest
from numpy.testing import assert_allclose

from face.studies import channel_center as center
from face.studies import channel_constraint, channel_screen
from face.studies import channel_transfer as ct
from face.studies.quality_alignment import _unit


def test_support_avoids_scored_slots_and_sharing():
    rng = np.random.default_rng(332)
    r, p = rng.normal(size=(2, 6, 10, 9))
    out = center.supported_scores(r, p)
    for a, b in np.ndindex(5, 5):
        left, right = center._groups(a, b)
        assert sorted(left + right + [a, b + 5]) == list(range(10))
        assert sum(i < 5 for i in left) == sum(i < 5 for i in right) == 2
        for order, (i, j) in enumerate(((left, right), (right, left))):
            x = _unit(r[1, a] + p[1, i].mean(0))
            y = _unit(r[3, b + 5] + p[3, j].mean(0))
            assert_allclose(out[0, order, 1, 3, 5 * a + b], x @ y)
            x = _unit(r[2, [a, *i]].mean(0))
            y = _unit(r[2, [b + 5, *j]].mean(0))
            assert_allclose(out[1, order, 2, 2, 5 * a + b], x @ y)
    with pytest.raises(ValueError):
        center.supported_scores(r[:, :9], p[:, :9])


def test_weighted_log_tar_matches_direct_pair_counts_with_ties():
    rng = np.random.default_rng(333)
    n = 15
    scores = np.round(rng.uniform(-1, 1, size=(n, n, 25)), 2)
    scores = np.minimum(scores, 0.99)
    scores[0, 0, 5:10] = 0.995
    scores[0, 0, :5] = 1.0
    scores[0, 1, 0] = 1.0
    scores[1, 2, :2] = 0.997
    w = np.vstack((np.ones(n, int), rng.multinomial(n, np.ones(n) / n, 12)))
    ref = []
    for weights in w:
        counts = np.outer(weights, weights)
        np.fill_diagonal(counts, 0)
        neg = np.sort(np.repeat(scores, counts.ravel().repeat(25)))
        genuine = np.repeat(scores[np.arange(n), np.arange(n)], weights, axis=0)
        fmr = 1 - np.searchsorted(neg, genuine, side="left") / len(neg)
        ref.append(-np.log10(np.clip(fmr * 1000, 0.1, 1)).mean())
    assert 0 < ref[0] < 1
    assert_allclose(center._area(scores, w), ref, atol=1e-12)


def test_exclude_both_labels_preserving_fold_membership_and_order():
    x = np.repeat(np.eye(12)[:, None], 10, axis=1)
    x[7] = x[1]
    x[10] = x[6]
    parts = (np.array([3, 1, 0, 2]), np.arange(4, 8), np.arange(8, 12))
    keep, meta = channel_screen.exclude_pairs(x, parts)
    assert [list(k) for k in keep] == [[3, 0, 2], [4, 5], [8, 9, 11]]
    assert meta["pairs"] == 66 and meta["flagged"] == 2
    assert meta["cross_over_half"] == 200
    with pytest.raises(ValueError):
        channel_screen.exclude_pairs(x, (*parts[:2], parts[0]))


def test_refit_cannot_use_excluded_or_test_rows(monkeypatch):
    monkeypatch.setattr(ct, "split", lambda _: np.split(np.arange(25), [8, 18]))
    rng = np.random.default_rng(334)
    z, u = rng.normal(size=(2, 25, 3, 10, 8))
    train, val = np.arange(2, 7), np.arange(9, 18)
    expected, models = ct.select_owners(
        "fei", {42: (z, u)}, None, "channel", train, val
    )
    outside = np.setdiff1d(np.arange(len(z)), np.r_[train, val])
    z[outside], u[outside] = np.nan, np.nan
    actual, after = ct.select_owners("fei", {42: (z, u)}, None, "channel", train, val)
    assert actual == expected
    assert_allclose(after[42].B, models[42].B)
    with pytest.raises(ValueError, match="locked partition"):
        ct.select_owners("fei", {42: (z, u)}, None, "channel", train, np.r_[val, 18])


def test_original_penalty_continuity_and_center_drift_after_l2():
    rng = np.random.default_rng(335)
    u, z = rng.normal(size=(2, 6, 3, 10, 12))
    solve = channel_constraint.constrained
    assert_allclose(solve(z, u, penalty=0), ct.regression(z, u, "channel"), atol=1e-12)
    assert_allclose(solve(z, u, penalty=1e6), solve(z, u), atol=1e-6)
    x = z[:, 0] - z[:, 0].mean((0, 1))
    p = (u[:, 0] - u[:, 0].mean((0, 1))) @ solve(z, u)
    assert_allclose(p.mean(1), 0, atol=1e-12)
    assert channel_constraint._drift(x, p, np.ones(12)) > 1e-6
    with pytest.raises(ValueError):
        solve(z, u, penalty=-1)
