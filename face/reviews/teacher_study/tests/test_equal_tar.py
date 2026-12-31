"""Synthetic regression checks of paired, draw-specific equal-TAR diagnostics."""

import numpy as np
import pytest
from face.reviews.teacher_study.analysis.equal_tar import (
    _false_accepts,
    _match,
    compare,
)
from numpy.testing import assert_allclose, assert_array_equal


def _expand(z, owners, covered, goal):
    true = z.diagonal(axis1=1, axis2=2)[:, owners].ravel()
    cut = np.sort(true)[-goal] if goal else np.inf
    neg = owners[:, None] != owners[None, :]
    accept = (z[:, owners][:, :, owners] >= cut) & neg
    mask = covered[:, owners]
    mixed = mask[:, :, None] != mask[:, None, :]
    return (
        cut,
        (true >= cut).sum(),
        accept.sum(),
        (accept & mixed).sum(),
        len(z) * neg.sum(),
        mixed.sum(),
    )


@pytest.mark.parametrize("tied", [True, False])
def test_quantiles_and_all_draws_against_explicit_owner_copies(tied):
    n, slots, reps, seed = 11, 4, 89, 18
    rng = np.random.default_rng(9125)
    a, b, base = rng.normal(size=(3, slots, n, n))
    if tied:
        a, b, base = [z.round(0) for z in (a, b, base)]
    covered = rng.random((slots, n)) > 0.5
    result = compare(a, b, base, 0.0, reps=reps, seed=seed, covered=covered)
    assert result["redrawn"] == 0
    w = np.random.default_rng(seed).multinomial(n, np.ones(n) / n, reps)
    w = np.vstack([np.ones(n, dtype=int), w])
    goals = np.array(
        [
            (base.diagonal(axis1=1, axis2=2)[:, np.arange(n).repeat(row)] > 0).sum()
            for row in w
        ]
    )
    assert result["target_tp"] == goals[0] and np.ptp(goals) > 0
    counts = {}
    for key, z in (("a", a), ("b", b)):
        expanded = [
            _expand(z, np.arange(n).repeat(row), covered, goal)
            for row, goal in zip(w, goals, strict=True)
        ]
        cut, tp, fa, fa1, neg, mixed = np.array(expanded).T
        thresholds, actual = _match(z, w, goals)
        total, one = _false_accepts(z, w, thresholds, covered)
        assert_array_equal(thresholds, cut)
        assert_array_equal(actual, tp)
        assert_array_equal(total, fa)
        assert_array_equal(one, fa1)
        assert result["cut_" + key] == cut[0]
        assert result["tp_" + key] == tp[0] and result["fa_" + key] == fa[0]
        assert result["fa1_" + key] == fa1[0]
        assert result["tied_draws_" + key] == (tp[1:] > goals[1:]).sum()
        assert result["max_excess_" + key] == (tp[1:] - goals[1:]).max()
        counts[key] = fa, fa1
    for k, den, index in [("far_ppm", neg, 0), ("fmr1_ppm", mixed, 1)]:
        delta = (counts["a"][index] - counts["b"][index]) * 1e6 / den
        assert_allclose(result[k], delta[0])
        assert_allclose(
            [result[k + "_lo"], result[k + "_hi"]],
            np.quantile(delta[1:], [0.025, 0.975]),
        )


def test_ties_accept_all_at_boundary_and_base_stays_strict():
    a = np.array([[[4, 4, 3], [2, 4, 5], [1, 0, 4]]])
    b = np.array([[[8, 7, 1], [7, 7, 6], [3, 2, 5]]])
    out = compare(a, b, b, 5, reps=80)
    assert out["target_tp"] == 2 and out["cut_a"] == 4 and out["cut_b"] == 7
    assert out["tp_a"] == 3 and out["excess_tp_a"] == 1
    assert out["tp_b"] == 2 and out["excess_tp_b"] == 0
    assert out["inclusive"] and not out["interpolated"]
    assert out["fa_a"] == out["fa_b"] == 2


def test_empty_and_full_target_use_extreme_cutoffs():
    z = np.arange(18).reshape(2, 3, 3)
    base = np.ones_like(z)
    known = np.zeros(3, dtype=bool)
    empty = compare(z, z, base, 1, reps=31, covered=known)
    assert empty["target_tp"] == empty["tp_a"] == empty["fa_a"] == 0
    assert empty["cut_a"] == np.inf
    assert empty["far_ppm_lo"] == empty["far_ppm_hi"] == 0
    assert empty["fmr1_ppm"] is None and empty["fa1_reps"] == 0
    full = compare(z, z, base, 0.99, reps=31)
    assert full["target_tp"] == full["tp_b"] == 6
    assert full["cut_b"] == 0 and full["fa_b"] == 12


def test_deterministic_monotone_reexpression_preserves_point_and_interval():
    rng = np.random.default_rng(633)
    a, base = rng.normal(size=(2, 3, 20, 20))
    mask = np.arange(20) % 2 == 0
    out = compare(a, 2 * a + 1, base, -0.6, covered=mask, reps=64)
    assert out == compare(
        a, 2 * a + 1, base, -0.6, covered=np.tile(mask, (3, 1)), reps=64
    )
    assert all(v == 0 for k, v in out.items() if "_ppm" in k)


def test_invalid_inputs():
    z = np.eye(6)[None]
    for a, b, base in [(z[0], z[0], z[0]), (z, z[:, :4], z), (z, z, z * np.nan)]:
        with pytest.raises(ValueError):
            compare(a, b, base, 0.5, reps=10)
    with pytest.raises(ValueError, match="coverage"):
        compare(z, z, z, 0.5, reps=10, covered=np.array([True, False]))
