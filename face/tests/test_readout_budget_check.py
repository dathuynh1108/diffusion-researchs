import numpy as np
import pytest

from face.studies import readout, readout_budget
from face.studies import readout_budget_check as check
from face.studies import readout_budget_export as export
from face.studies.quality_alignment import _unit


def _make(views):
    rng = np.random.default_rng(948)
    x = rng.normal(size=(12, 3, views, 7, 3))
    f = rng.normal(size=(21, 7))
    y = x.reshape(*x.shape[:3], -1) @ f + rng.normal(size=7)
    fit, val = np.arange(5), np.arange(5, 9)
    block = readout.Inputs.build(x[:9], y[:9]).block(fit, val)
    xt = x[9:, 0]
    yt = y[9:, 0]
    return block, x[fit], (xt, yt), f


@pytest.mark.parametrize("views", [4, 10])
@pytest.mark.parametrize("method", check.METHODS)
def test_future_images_do_not_change_the_chosen_threshold_or_model(views, method):
    block, x, (xt, yt), f = _make(views)
    whole = check.append_held(block, x, (xt, yt))
    altered = check.append_held(block, x, (xt + 1.5, yt + 0.24))
    choice = {
        "method": method,
        "rate": 0.01,
        "step": 4,
        "ridge": 4 if method == "warm" else 2,
        "strength": 10,
    }
    model, res = check.replay(block, choice)
    val = _unit((res @ model.axes) * model.scale(10))
    area, cut, strict = check.ct.calibrate(readout_budget.pairs(val))
    choice.update(log_tar=area, cut=cut, strict=strict)
    first = check.verify(whole, choice, len(val))
    other = check.verify(altered, choice, len(val))
    assert first.shape == (3, views, 7)
    assert not np.allclose(first, other)
    if method in export.METHODS:
        weight, bias, reference = export.parameters(whole, x, f, choice)
        reconstructed = _unit(xt.reshape(3, views, 21) @ weight + bias)
        np.testing.assert_allclose(reconstructed, reference[len(val) :], atol=1e-10)
        np.testing.assert_allclose(
            reference[len(val) :] @ reference[len(val) :].transpose(0, 2, 1),
            first @ first.transpose(0, 2, 1),
            atol=1e-10,
        )
    choice.update(cut=cut + 0.01)
    with pytest.raises(ArithmeticError, match="Validation drift"):
        check.verify(whole, choice, len(val))


def test_mismatched_layout_or_seed_is_rejected():
    block, x, (xt, yt), _ = _make(4)
    with pytest.raises(ValueError, match="layout"):
        check.append_held(block, x, (xt[:, :3], yt))
    draws = {name: np.full((4, 6, 101), 0.8) for name in check.METHODS}
    draws["long"] -= 0.04
    draws["warm"] += 0.02
    rows = {r["method"]: r for r in check.effects("muct", draws)}
    assert rows["spatial_minus_long"]["log_tar"] == pytest.approx(0.04)
    assert rows["warm_minus_long"]["log_tar_low"] == pytest.approx(0.06)
    draws["joint"] = draws["joint"][:-1]
    with pytest.raises(ValueError, match="seeds"):
        list(check.effects("muct", draws))
