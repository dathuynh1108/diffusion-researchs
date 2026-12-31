"""Directly expand sampled people to check the paired compressed calculation."""

import numpy as np
import pytest
from face.reviews.teacher_study.analysis.cluster_ci import _roc, compare
from numpy.testing import assert_allclose, assert_array_equal


def _expanded(z, owners, threshold, denom, covered):
    """Off-diagonal copies of the same original owner are excluded."""
    different = owners[:, None] != owners
    pos = z.diagonal(axis1=-2, axis2=-1)[:, owners]
    neg = z[:, owners][:, :, owners][:, different]
    member = covered[:, owners]
    mixed = (member[:, :, None] != member[:, None, :])[:, different]
    cut = np.sort(neg.ravel())[::-1][neg.size // denom]
    counts = np.array(
        [
            [(pos > t).sum(), (neg > t).sum(), ((neg > t) & mixed).sum()]
            for t in (threshold, cut)
        ]
    )
    return counts, np.array([pos.size, neg.size, mixed.sum()]), cut


@pytest.mark.parametrize("denom", [7, 1000])
def test_point_and_intervals_against_direct_resampling(denom):
    n, reps, seed = 13, 101, 300
    rng = np.random.default_rng(22)
    a, b = rng.integers(-8, 9, size=(2, 3, n, n))
    covered = rng.random((3, n)) > 0.55
    out = compare(a, b, 2, 3, denom, covered=covered, reps=reps, seed=seed)
    w = np.random.default_rng(seed).multinomial(n, np.ones(n) / n, reps)
    assert out["redrawn"] == 0
    deltas = []
    for index, row in enumerate(np.vstack([np.ones(n, dtype=int), w])):
        owners = np.arange(n).repeat(row)
        left, sizes, ta = _expanded(a, owners, 2, denom, covered)
        right, _, tb = _expanded(b, owners, 3, denom, covered)
        assert min(sizes) > 0
        if index == 0:
            assert out["roc_cut_a"] == ta and out["roc_cut_b"] == tb
            assert_array_equal(
                [out["genuine"], out["impostors"], out["impostors1"]], sizes
            )
            for label, counts in (("a", left), ("b", right)):
                for i, rule in enumerate(("fixed", "roc")):
                    for j, name in enumerate(("tp", "fa", "fa1")):
                        assert out[f"{rule}_{name}_{label}"] == counts[i, j]
        deltas.append((left - right) * [100.0, 1e6, 1e6] / sizes)
    expected = np.asarray(deltas)
    for i, rule in enumerate(("fixed", "roc")):
        for j, field in enumerate(("tar_pp", "far_ppm", "fmr1_ppm")):
            prefix = f"{rule}_{field}"
            assert_allclose(out[prefix], expected[0, i, j])
            assert_allclose(
                [out[prefix + "_lo"], out[prefix + "_hi"]],
                np.quantile(expected[1:, i, j], [0.025, 0.975]),
            )


def test_fallback_when_highest_owner_is_not_sampled_and_ties_cross_tail():
    # All 3*40 very high negatives share owner 0, more than the initial tail.
    z = np.random.default_rng(60).random((3, 41, 41))
    z[:, 0, :] = 10.0
    w = np.ones((2, 41), dtype=int)
    w[1, 0], w[1, 1] = 0, 2
    covered = np.tile(np.arange(41) % 2 == 0, (3, 1))
    budget = 3 * (41**2 - (w * w).sum(1)) // 1000
    cuts, fa, one = _roc(z, w, budget, covered)
    assert cuts[0] == 10.0 and fa[0] == one[0] == 0
    assert cuts[1] < 1.0 and fa[1] > 0
    for i, row in enumerate(w):
        counts, _, t = _expanded(z, np.arange(41).repeat(row), 0, 1000, covered)
        assert t == cuts[i]
        assert_array_equal(counts[1, 1:], [fa[i], one[i]])


def test_deterministic_paired_intervals_when_scores_are_reexpressed():
    a = np.random.default_rng(881).normal(size=(24, 24))
    b = 2 * a + 1
    covered = np.arange(24) < 13
    first = compare(a, b, 0.2, 1.4, 5, reps=50, covered=covered)
    assert first == compare(
        a[None], b[None], 0.2, 1.4, 5, reps=50, covered=covered[None]
    )
    for key, value in first.items():
        if "_pp" in key:
            assert value == 0
    assert all(type(s) in (int, float) for s in first.values())


def test_reversing_methods_flips_differences_and_interval_endpoints():
    a, b = np.random.default_rng(111).normal(size=(2, 4, 18, 18))
    x = compare(a, b, 0.35, 0.65, 10, reps=80)
    y = compare(b, a, 0.65, 0.35, 10, reps=80)
    for rule in ("fixed", "roc"):
        for rate in ("tar_pp", "far_ppm"):
            k = rule + "_" + rate
            assert x[k] == -y[k]
            assert_allclose(
                [x[k + "_lo"], x[k + "_hi"]], [-y[k + "_hi"], -y[k + "_lo"]], atol=1e-10
            )


def test_degenerate_draws_and_empty_mixed_stratum():
    z = np.ones((2, 2))
    result = compare(z, z, 1, 1, 10000, reps=50, covered=np.zeros(2, dtype=bool))
    assert result["redrawn"] > 0
    assert result["fixed_tp_a"] == result["fixed_fa_b"] == 0
    assert result["impostors1"] == result["fa1_reps"] == 0
    assert result["roc_fmr1_ppm"] is None and result["fixed_fmr1_ppm_hi"] is None
    assert result["roc_far_ppm"] == result["roc_tar_pp"] == 0


def test_invalid_scores_and_settings():
    z = np.eye(3)
    for a, b, cut, d in [
        (z, z[None], 0, 3),
        (z[:2], z[:2], 0, 3),
        (z, z, np.nan, 3),
        (z, z, 0, 1),
        (z, z * np.nan, 0, 3),
    ]:
        with pytest.raises(ValueError):
            compare(a, b, cut, 0, d, reps=5)
    with pytest.raises(ValueError, match="coverage"):
        compare(z, z, 0, 0, 3, reps=5, covered=np.zeros(2, dtype=bool))
