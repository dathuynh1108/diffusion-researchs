"""Synthetic checks of paired cross-fit validation. No private files are read."""

import numpy as np
import pytest
from face.reviews.teacher_study.analysis.benchmark import cutoff
from face.reviews.teacher_study.analysis.cfp import Panel, unit
from face.reviews.teacher_study.analysis.validation import (
    _calibrate,
    _counts,
    run,
    splits,
)
from numpy.testing import assert_allclose, assert_array_equal


def test_rotations_cover_all_owners_without_leakage():
    counts = np.zeros((2, 474), dtype=int)
    for rep, fold, fit, a, b in splits(2, 1513):
        assert fold in (0, 2, 4, 6, 8)
        assert (len(fit), len(a), len(b)) == (100, 187, 187)
        assert_array_equal(np.sort(np.r_[fit, a, b]), np.arange(474))
        counts[rep, a] += 1
        counts[rep, b] += 1
    for freq in counts:
        assert_array_equal(np.bincount(freq), [0, 0, 0, 26, 448])


def _expanded(z, weights):
    owner = np.arange(len(weights)).repeat(weights)
    trial = z[..., owner, :][..., owner]
    pos = z.diagonal(axis1=-2, axis2=-1)[..., owner]
    neg = trial[..., owner[:, None] != owner]
    return pos.ravel(), neg.ravel()


def test_reweighting_matches_explicit_owners_with_ties_and_transfer_shift():
    rng = np.random.default_rng(2238)
    n = 23
    w = rng.poisson(1, (10, n))
    a, b = [rng.integers(-20, 20, (4, 4, n, n)) for _ in range(2)]
    side = _calibrate(a, w, (1000, 10000))
    for d, cuts in side.limits.items():
        for draw, mult in enumerate(w):
            pos, neg = _expanded(a, mult)
            assert_array_equal(side.totals[draw], [pos.size, neg.size])
            assert np.sort(neg)[::-1][len(neg) // d] == cuts[draw]
        for z in (a, b + 80, b - 80):
            actual = _counts(_calibrate(z, w, (d,)), cuts)
            for row, mult, t in zip(actual, w, cuts, strict=True):
                pos, neg = _expanded(z, mult)
                assert_array_equal(row, [(pos > t).sum(), (neg > t).sum()])


def test_extreme_tail_concentration_when_owners_are_absent():
    z = np.random.default_rng(92).random((4, 4, 34, 34))
    z[..., :15, :] += 10
    w = np.ones((2, 34), dtype=int)
    w[1, :15] = 0
    side = _calibrate(z, w, (1000,))
    pos, neg = _expanded(z, w[1])
    t = np.sort(neg)[::-1][len(neg) // 1000]
    assert side.limits[1000][1] == t
    assert_array_equal(
        _counts(side, side.limits[1000])[1], [(pos > t).sum(), (neg > t).sum()]
    )


def test_fold_thresholds_and_paired_intervals():
    rng = np.random.default_rng(221)
    z = unit(rng.normal(size=(474, 14, 8)))
    panel = Panel(z, np.broadcast_to(np.arange(474)[:, None], (474, 14)))
    expected = []

    def score(fit, target):
        assert not set(fit.yaw[:, 0]).intersection(target.yaw[:, 0])
        a = target.z[:, :4].swapaxes(0, 1)
        q = target.z[:, 10:].swapaxes(0, 1)
        matrix = q[None] @ a[:, None].swapaxes(-1, -2)
        expected.append(cutoff(matrix, 10000))
        # Known positive control: change only genuine entries and leave all impostors fixed.
        return {"same": 2 * matrix, "base": matrix, "signal": matrix + 3 * np.eye(187)}

    result = run({"synthetic": panel}, score, base="base", draws=35, denoms=(10000,))
    assert len(expected) == 10
    assert len(result["folds"]) == 60
    for r in result["folds"]:
        source = r["fold"] ^ (r["rule"] == "transfer")
        assert r["threshold"] == expected[source] * (2 if r["method"] == "same" else 1)
        if r["rule"] == "roc":
            assert r["fa"] == 55
    for row in result["summary"]:
        assert row["owners"] == 474 and row["genuine"] == 29920
        assert row["impostors"] == 5565120
        assert row["far_ppm_lo"] == row["far_ppm_hi"] == row["far_ppm"] == 0
        if row["method"] == "signal":
            assert row["wins"] == 10 and row["lost"] == 0
            assert_allclose(row["delta_margin"], 3)
            assert row["tar"] == 1 and row["tar_pp_lo"] > 99
        else:
            assert row["ties"] == 10
            assert row["tar_pp_lo"] == row["tar_pp_hi"] == row["tar_pp"] == 0
    with pytest.raises(ValueError, match="method names"):
        run({"synthetic": panel}, lambda *_: {}, draws=1)


def test_interval_uses_one_shared_owner_weight_across_all_folds():
    seed, draws = 324, 55
    ids = np.arange(474)
    panel = Panel(np.ones((474, 14, 1)), np.broadcast_to(ids[:, None], (474, 14)))
    exposures = np.zeros(474)

    def score(fit, target):
        owners = target.yaw[:, 0]
        exposures[owners] += 1
        # All negative scores tie at zero. Only owners divisible by 7 gain.
        baseline = np.zeros((4, 4, 187, 187))
        return {"baseline": baseline, "gain": baseline + np.diag(owners % 7 == 0)}

    result = run({"a": panel}, score, seed=seed, draws=draws, denoms=(10000,))
    draws_per_owner = np.random.default_rng(seed + 1).multinomial(
        474, np.ones(474) / 474, draws
    )
    weighted = draws_per_owner * exposures
    tar = 100 * weighted[:, ::7].sum(1) / weighted.sum(1)
    for row in result["summary"]:
        if row["method"] == "gain":
            assert_allclose(row["tar_pp"], 100 * exposures[::7].sum() / exposures.sum())
            assert_allclose(
                [row["tar_pp_lo"], row["tar_pp_hi"]], np.quantile(tar, [0.025, 0.975])
            )
