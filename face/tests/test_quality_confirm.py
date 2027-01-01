from itertools import combinations

import numpy as np
import pytest

from face.studies import quality_confirm as confirm


def test_multiplicity_weighted_rates_with_ties_and_unbounded_dots():
    rng = np.random.default_rng(27)
    z = rng.integers(-1, 2, size=(35, 3, 5)).astype(float)
    flags = rng.random((35, 3)) < 0.24
    weights = np.array([np.ones(35, dtype=int), np.arange(35) % 3])
    got = confirm.groups(z, flags, 1.0, weights)
    expected = np.zeros((4, 3, 2), int)
    for a, b in combinations(range(len(z) * 3), 2):
        i, j = a // 3, b // 3
        same = i == j
        w = weights[:, i] if same else weights[:, i] * weights[:, j]
        touched = flags.ravel()[a] or flags.ravel()[b]
        for group in (0, 1 if touched else 2):
            expected[int(not same), group] += w
            if z[i, a % 3] @ z[j, b % 3] > 1:
                expected[2 + int(not same), group] += w
    for name, values in zip(
        ("genuine", "impostors", "tp", "fa"), expected, strict=True
    ):
        np.testing.assert_array_equal(got[name], values)


def test_group_validation():
    x = np.ones((6, 3, 2))
    low = np.zeros((6, 3), bool)
    for z in (x, x * 10):
        with pytest.raises(ValueError):
            confirm.groups(z, low, 1.0, np.ones((1, 6), int))


def test_fmr_gap_reduction_and_one_sided_family_bound():
    values = np.linspace(0, 1, 101)
    new = {"fmr_gap": 1 - values, "log_tar": values, "low_tar": values}
    base = {
        "fmr_gap": np.ones_like(values),
        "log_tar": 0 * values,
        "low_tar": 0 * values,
    }
    results = list(confirm._effects({"graph": base, "inverse": new}))
    assert len(results) == 3
    for r in results:
        assert r["lower_family"] == pytest.approx(np.quantile(values[1:], 0.05 / 3))
