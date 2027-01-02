import itertools

import numpy as np
import pytest

from face.studies import margin_spatial, readout
from face.studies import readout_budget as budget


def test_pgu_split_and_session_pair_order():
    fit, val, test = budget.pgu_split()
    assert tuple(map(len, (fit, val, test))) == (50, 56, 100)
    np.testing.assert_array_equal(np.sort(np.r_[fit, val, test]), np.arange(206))
    x = np.random.default_rng(163).normal(size=(8, 4, 5)) * 0.1
    got = budget.pairs(x)
    np.testing.assert_allclose(got[2, 5], (x[2, :2] @ x[5, 2:].T).ravel())
    with pytest.raises(ValueError):
        budget.pairs(x[:, :2])


@pytest.mark.parametrize("v", [4, 10])
def test_projection_and_centering_generalize_to_new_view_count(v):
    rng = np.random.default_rng(48)
    maps = rng.normal(size=(8, 3, v, 4, 3))
    x = maps.reshape(8, 3, v, 12)
    f = rng.normal(size=(12, 4))
    y = x @ f + 0.2
    train, val = np.array([6, 1, 4, 2]), np.array([3, 0, 7])
    block = readout.Inputs.build(maps, y).block(train, val)
    fit = x[train].reshape(-1, 12)
    whole = np.r_[fit, x[val, 0].reshape(-1, 12)]
    centered = whole - x[train, 0].mean((0, 1))
    np.testing.assert_allclose(
        margin_spatial.centered_kernel(block),
        centered @ centered[: len(fit)].T,
        atol=1e-11,
    )
    _, _, head = block.adapt("spatial", ridge=2.0)
    a = (x[train] - x[train].mean(2, keepdims=True)).reshape(-1, 12)
    alpha = 2 * np.square(a).sum() / len(fit)
    expected = np.linalg.solve(a.T @ a + alpha * np.eye(12), alpha * f)
    np.testing.assert_allclose(f - head.update(maps[train]), expected, atol=1e-11)
    with pytest.raises(ValueError, match="Ridge"):
        block.adapt("output", ridge=0.0)
    assert block.validation(block.y).shape == (len(val), v, 4)


def _rows(extended):
    methods = ("long", "warm") if extended else budget.METHODS
    for method in methods:
        if method in budget.REGRESSIONS:
            cases = ((r, 0, 0) for r in budget.RIDGES)
        elif method in ("long", "warm", "joint"):
            rates, steps = (
                (budget.LONG_RATES, budget.LONG_STEPS)
                if extended
                else (budget.RATES, budget.STEPS)
            )
            cases = (
                (4 if method == "warm" else 0, r, s)
                for r, s in itertools.product(rates, steps)
            )
        else:
            cases = [(0, 0, 0)]
        for (ridge, rate, step), strength, seed in itertools.product(
            cases, budget.STRENGTHS, budget.image_train.SEEDS
        ):
            yield {
                "panel": "pgu",
                "seed": seed,
                "method": method,
                "ridge": ridge,
                "rate": rate,
                "step": step,
                "strength": strength,
                "log_tar": 0.51 if strength == 100 and seed != 42 else 0.5,
            }


@pytest.mark.parametrize("extended,n", [(False, 96), (True, 192)])
def test_budget_selects_common_configuration_and_requires_complete_grid(extended, n):
    rows = list(_rows(extended))
    result = list(budget.select("pgu", rows, extended))
    assert all(
        r["strength"] == 100 and r["log_tar"] == pytest.approx(0.5075) for r in result
    )
    assert result[0]["candidates"] == n
    with pytest.raises(ValueError, match="Duplicate"):
        list(budget.select("pgu", rows + rows[:1], extended))
    with pytest.raises(ValueError, match="Incomplete"):
        list(budget.select("pgu", rows[:-1], extended))
    with pytest.raises(ValueError, match="budget"):
        list(budget.select("pgu", rows[4:], extended))
