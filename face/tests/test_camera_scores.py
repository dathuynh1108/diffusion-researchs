"""Independent MUCT scoring checks using synthetic owners and explicit resampling."""

import numpy as np
import pytest
from numpy.testing import assert_allclose, assert_array_equal

from face.studies import camera_scores

CAMERAS = {
    "same": np.eye(5, dtype=bool),
    "cross": ~np.eye(5, dtype=bool),
    "all": np.ones((5, 5), dtype=bool),
}


def _panel(rng, n, d=16, tied=False):
    shape = (n, 2, 5, d)
    if tied:
        # Binary fractions give exact ties at the first excluded impostor.
        prototype = rng.choice([-0.25, 0.25], size=(n, 1, 1, 16))
        return prototype * np.where(rng.random(shape) < 0.08, -1, 1)
    x = rng.standard_normal(shape)
    x += 1.3 * rng.standard_normal((n, 1, 1, d))
    x += 0.4 * rng.standard_normal((1, 1, 5, d))
    return x / np.linalg.norm(x, axis=-1, keepdims=True)


def _samples(n, m, reps, seed):
    yield np.arange(n), np.arange(m)
    rng = np.random.default_rng(seed)
    for _ in range(reps):
        while True:
            val = rng.integers(n, size=n)
            test = rng.integers(m, size=m)
            if len(set(val)) > 1 and len(set(test)) > 1:
                yield val, test
                break


def _expand(x, owners):
    # Both roles share a resampled list. Repeated copies of an owner form
    # one genuine comparison per copy and never an impostor comparison.
    first, last = x[owners, 0], x[owners, 1]
    positive = np.einsum("nid,njd->nij", first, last)
    pairs = np.einsum("nid,mjd->nmij", first, last)
    return positive, pairs[owners[:, None] != owners[None, :]]


def _direct(pos, neg, cut):
    descending = np.sort(neg)[::-1]
    budget = len(neg) // 1000
    # Integrate over every constant-budget interval of the test ROC.
    area = 0.0
    for k in range(budget + 1):
        lower = max(1e-4, k / len(neg))
        upper = min(1e-3, (k + 1) / len(neg))
        if upper > lower:
            area += np.log10(upper / lower) * np.mean(pos > descending[k])
    return {
        "tar": np.mean(pos > cut),
        "fmr": np.mean(neg > cut),
        "roc": np.mean(pos > descending[budget]),
        "log_tar": area,
        "separation": (pos.mean() - neg.mean()) / neg.std(),
    }


@pytest.mark.parametrize("tied", [False, True])
def test_all_measures_match_expanded_draws_and_strict_tie_rule(tied):
    rng = np.random.default_rng(4256)
    val, test = (_panel(rng, n, tied=tied) for n in (12, 19))
    reps, seed = 21, 752
    cuts, results = camera_scores.evaluate(val, test, reps, seed)
    assert cuts.shape == (reps + 1,)
    assert np.ptp(cuts) > 0
    assert set(results) == {*CAMERAS, "cross_minus_same"}
    for r, (v, t) in enumerate(_samples(len(val), len(test), reps, seed)):
        _, calibration = _expand(val, v)
        negatives = np.sort(calibration.ravel())[::-1]
        cut = negatives[len(negatives) // 1000]
        assert_allclose(cuts[r], cut, rtol=0, atol=1e-14)
        pos, neg = _expand(test, t)
        if tied and r == 0:
            assert (negatives > cut).sum() < len(negatives) // 1000
            assert (negatives == cut).sum() > 1 and (pos == cut).any()
        expected = {
            name: _direct(pos[:, mask].ravel(), neg[:, mask].ravel(), cut)
            for name, mask in CAMERAS.items()
        }
        expected["cross_minus_same"] = {
            key: value - expected["same"][key]
            for key, value in expected["cross"].items()
        }
        for group, values in expected.items():
            assert results[group].keys() == values.keys()
            for key, reference in values.items():
                draws = results[group][key]
                assert draws.shape == (reps + 1,)
                assert_allclose(draws[r], reference, rtol=0, atol=1e-13)


def test_low_transferred_cut_preserves_impostors_beyond_the_roc_tail():
    rng = np.random.default_rng(6945)
    val = _panel(rng, 3)
    val[:, 1] = -val[:, 0]
    val[:, 0, :, 0] = 25
    val[:, 1, :, 0] = -25
    val /= np.linalg.norm(val, axis=-1, keepdims=True)
    test = _panel(rng, 5)
    cuts, results = camera_scores.evaluate(val, test, reps=13, seed=705)
    for r, (v, t) in enumerate(_samples(3, 5, 13, 705)):
        _, calibration = _expand(val, v)
        assert_allclose(cuts[r], calibration.max(), rtol=0, atol=1e-14)
        _, neg = _expand(test, t)
        for group, mask in CAMERAS.items():
            fmr = (neg[:, mask] > cuts[r]).mean()
            assert fmr > 0.9
            assert results[group]["fmr"][r] == fmr


@pytest.mark.parametrize("n,d", [(276, 512), (275, 128)])
def test_fixed_split_and_production_layout(n, d):
    x = _panel(np.random.default_rng(25), n, d).astype(np.float32)
    val, test = camera_scores.split(x)
    ids = np.random.default_rng(7842).permutation(n)
    assert_array_equal(val, x[ids[: n // 2]])
    assert_array_equal(test, x[ids[n // 2 :]])
    cuts, groups = camera_scores.evaluate(val, test, reps=3)
    assert np.isfinite(cuts).all()
    for key in ("tar", "fmr"):
        expected = (groups["same"][key] + 4 * groups["cross"][key]) / 5
        assert_allclose(groups["all"][key], expected, atol=1e-15)


def test_reject_invalid_layout_vectors_and_degenerate_impostors():
    x = _panel(np.random.default_rng(724), 7)
    for bad in (x[:1], x[:, :1], x[:, :, :4], x[:, 0], x * 2, x * np.nan):
        with pytest.raises(ValueError):
            camera_scores.evaluate(bad, x, reps=0)
        with pytest.raises(ValueError):
            camera_scores.evaluate(x, bad, reps=0)
    with pytest.raises(ValueError):
        camera_scores.evaluate(x, np.pad(x, ((0, 0), (0, 0), (0, 0), (0, 1))), reps=0)
    with pytest.raises(ValueError):
        camera_scores.evaluate(x, x, reps=-1)
    with pytest.raises(ValueError, match="impostor variation"):
        camera_scores.evaluate(x, np.full_like(x, 0.25), reps=0)
