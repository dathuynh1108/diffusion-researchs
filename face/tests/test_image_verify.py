"""Compare the bounded-memory verifier with exhaustive synthetic image pairs."""

from itertools import pairwise

import numpy as np
import pytest
from numpy.testing import assert_allclose, assert_array_equal

from face.studies import image_verify


def _unit(z):
    return z / np.linalg.norm(z, axis=-1, keepdims=True)


def _pairs(z, owners):
    # Materialize all cells only in this small reference implementation.
    n = len(z)
    flat = _unit(z.astype(float)).reshape(n * 10, -1)
    gram = (flat @ flat.T).clip(-1, 1).reshape(n, 10, n, 10)
    i, j = np.triu_indices(10, k=1)
    true = gram[owners[:, None], i, owners[:, None], j].ravel()
    first, second = np.triu_indices(n, k=1)
    a, b = owners[first], owners[second]
    keep = a != b
    false = gram[a[keep], :, b[keep], :].ravel()
    return true, np.sort(false)[::-1]


def _direct(val, test, reps, seed):
    rng = np.random.default_rng(seed)
    results = []
    for r in range(reps + 1):
        while True:
            v, t = (
                rng.integers(n, size=n) if r else np.arange(n)
                for n in (len(val), len(test))
            )
            if v.min() != v.max() and t.min() != t.max():
                break
        _, cal = _pairs(val, v)
        positive, negative = _pairs(test, t)
        n = len(negative)
        row = {}
        for d in (1000, 10000):
            threshold = cal[len(cal) // d]
            row[f"threshold_{d}"] = threshold
            row[f"tar_{d}"] = (positive > threshold).mean()
            row[f"far_{d}"] = (negative > threshold).mean()
            row[f"roc_{d}"] = (positive > negative[n // d]).mean()
        # Directly integrate the step ROC between successive FA budgets.
        jumps = np.arange(n // 10000 + 1, n // 1000 + 1) / n
        grid = np.unique(np.r_[1e-4, jumps, 1e-3])
        row["log_tar"] = sum(
            np.log10(b / a) * (positive > negative[int(n * (a + b) / 2)]).mean()
            for a, b in pairwise(grid)
        )
        results.append(row)
    return {k: np.array([row[k] for row in results]) for k in results[0]}


def _compare(val, test, reps=29, seed=7811):
    actual = image_verify.summarize(val, test, reps=reps, seed=seed)
    expected = _direct(val, test, reps, seed)
    assert actual.keys() == expected.keys()
    for key, array in actual.items():
        assert array.shape == (reps + 1,)
        assert_allclose(array, expected[key], rtol=0, atol=1e-13, err_msg=key)
    return actual


def test_all_draws_match_direct_integration_across_owner_blocks(monkeypatch):
    monkeypatch.setattr(image_verify, "_BLOCK", 4)
    rng = np.random.default_rng(635)

    def panel(n):
        return _unit(rng.normal(size=(n, 10, 24)) + rng.normal(size=(n, 1, 24)))

    val, test = panel(17), panel(22)
    result = _compare(val, test, seed=801)
    for key, value in image_verify.summarize(val, test, reps=0).items():
        assert_array_equal(value, result[key][:1])
    assert np.ptp(result["threshold_10000"]) > 0
    assert np.any(result["tar_1000"] != result["roc_1000"])


def test_ties_strict_boundary_and_missing_high_weight_owners(monkeypatch):
    monkeypatch.setattr(image_verify, "_BLOCK", 3)
    panel = np.eye(20)[:, None].repeat(10, axis=1)
    val, test = panel.copy(), panel.copy()
    val[0, 0] = val[1, 0]  # Ten negative ties at one, budget 19 or 1.
    test[:3] = test[0]  # 300 equal scores exceed the initial tail.
    lengths = []
    tail = image_verify._tail

    def track(z, length):
        lengths.append(length)
        return tail(z, length)

    monkeypatch.setattr(image_verify, "_tail", track)
    result = _compare(val, test)
    assert max(lengths) > min(lengths)
    assert result["threshold_1000"][0] == 0
    assert result["threshold_10000"][0] == 1
    assert result["tar_1000"][0] == 1 and result["tar_10000"][0] == 0
    assert result["roc_1000"][0] == result["roc_10000"][0] == 0
    assert result["far_1000"][0] == 300 / 19000


def test_shift_below_retained_tail_uses_all_impostors(monkeypatch):
    monkeypatch.setattr(image_verify, "_BLOCK", 5)
    rng = np.random.default_rng(156)
    val, test = rng.normal(size=(2, 19, 10, 12))
    test[:, :, 0] += 7
    result = _compare(_unit(val), _unit(test), seed=5017)
    assert result["far_1000"][0] > 0.1
    assert np.ptp(result["far_1000"]) > 0


def test_two_owner_draws_remain_valid_and_preserve_all_ties():
    val = np.eye(2)[:, None].repeat(10, axis=1)
    test = np.ones_like(val) * val[0]
    result = _compare(val, test, reps=20)
    assert_array_equal(result["far_10000"], 1)
    assert_array_equal(result["tar_10000"], 1)
    assert_array_equal(result["log_tar"], 0)


def test_invalid_panels_and_bootstrap_size():
    z = np.ones((3, 10, 1))
    for bad in (
        z[:1],
        z[:, :9],
        z[:, 0],
        2 * z,
        np.nan * z,
        _unit(np.ones((3, 10, 2))),
    ):
        with pytest.raises(ValueError):
            image_verify.summarize(z, bad)
    for reps in (-1, 0.5):
        with pytest.raises(ValueError):
            image_verify.summarize(z, z, reps=reps)


def _five_pairs(z, owners):
    """Expand bootstrap copies and enumerate individual image pairs directly."""
    x = _unit(z[owners]).reshape(-1, z.shape[-1])
    i, j = np.triu_indices(len(x), 1)
    pair_scores = (x @ x.T).clip(-1, 1)[i, j]
    # A repeat of an existing owner is neither a new impostor nor a second
    # source of genuine pairs between copies. Only compare within each copy.
    true = i // 5 == j // 5
    false = owners[i // 5] != owners[j // 5]
    return pair_scores[true], np.sort(pair_scores[false])[::-1]


@pytest.mark.parametrize("case", ["generic", "ties", "shift"])
def test_five_views_all_outputs_against_exhaustive_image_pairs(case):
    rng = np.random.default_rng(5842)

    def panel(n):
        return rng.normal(size=(n, 5, 16)) + rng.normal(size=(n, 1, 16))

    val, test = panel(31), panel(37)
    if case == "ties":
        val, test = np.sign(val), np.sign(test)
    if case == "shift":
        test[:, :, 0] += 10
    val, test = _unit(val), _unit(test)
    reps, seed = 13, 1234
    result = image_verify.summarize(val, test, views=5, reps=reps, seed=seed)
    rng = np.random.default_rng(seed)
    for r in range(reps + 1):
        v, t = (
            rng.integers(n, size=n) if r else np.arange(n)
            for n in (len(val), len(test))
        )
        _, calibration = _five_pairs(val, v)
        genuine, negative = _five_pairs(test, t)
        n = len(negative)
        assert len(genuine) == 10 * len(test)
        if not r:
            assert n == 25 * len(test) * (len(test) - 1) // 2
        for d in (1000, 10000):
            cut = calibration[len(calibration) // d]
            assert_allclose(result[f"threshold_{d}"][r], cut, rtol=0, atol=1e-13)
            assert result[f"tar_{d}"][r] == (genuine > cut).mean()
            assert result[f"far_{d}"][r] == (negative > cut).mean()
            assert result[f"roc_{d}"][r] == (genuine > negative[n // d]).mean()
        jumps = np.arange(n // 10000 + 1, n // 1000 + 1) / n
        grid = np.unique(np.r_[1e-4, jumps, 1e-3])
        area = sum(
            np.log10(b / a) * (genuine > negative[int(n * (a + b) / 2)]).mean()
            for a, b in pairwise(grid)
        )
        assert_allclose(result["log_tar"][r], area, rtol=0, atol=1e-13)
    if case == "shift":
        assert result["far_1000"][0] > 0.1


def test_view_count_is_explicit_and_shared_across_splits():
    ten = np.ones((4, 10, 1))
    five = ten[:, :5]
    with pytest.raises(ValueError):
        image_verify.summarize(five, five, reps=0)
    for bad in (4, 6, 5.0, None):
        with pytest.raises(ValueError, match="views"):
            image_verify.summarize(five, five, views=bad, reps=0)
    for views in (5, 10):
        with pytest.raises(ValueError):
            image_verify.summarize(ten, five, views=views, reps=0)
    default = image_verify.summarize(ten, ten, reps=8)
    explicit = image_verify.summarize(ten, ten, reps=8, views=10)
    for key, values in default.items():
        assert_array_equal(values, explicit[key])
