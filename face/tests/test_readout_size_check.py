"""Synthetic checks for the fixed-size paired evaluation."""

import numpy as np
import pytest

from face.studies import readout_size as size
from face.studies import readout_size_check as study
from face.studies.quality_alignment import _unit
from face.studies.readout_budget_check import append_held


@pytest.mark.parametrize(("panel", "views"), [("pgu", 4), ("muct", 10)])
def test_validation_sets_thresholds_and_only_held_rows_are_scored(
    panel, views, tmp_path, monkeypatch
):
    rng = np.random.default_rng(9216)
    x = rng.normal(size=(48, 3, views, 6, 2))
    y = x.reshape(*x.shape[:3], -1) @ rng.normal(size=(12, 6))
    data = study.readout.Inputs.build(x, y)
    fit, val, held = np.split(rng.permutation(48), [16, 30])
    dev = data.block(fit, val)
    combined = append_held(dev, x[fit], (x[held, 0], y[held, 0]))
    held_only = data.block(fit, held)
    weights = study.camera_scores._draws(len(val), len(held), 13, 9213, views // 2)[1]

    monkeypatch.setattr(study, "REPORT", tmp_path)
    ref = tmp_path / "budget/size/points.csv"
    ref.parent.mkdir(parents=True)
    rows = [
        {
            "panel": panel,
            "seed": 42,
            "repeat": 1,
            "size": 16,
            "method": name,
            "ridge": 4.0,
            "strength": 30,
            "log_tar": area,
        }
        for name, area in size.rates(dev)
    ]
    study.metric_study._save(ref, rows)
    results = list(study.evaluate(combined, len(val), weights, panel, 42, 1))
    assert [r["method"] for r, _ in results] == list(size.METHODS)

    def pairs(block, method):
        model, residual, _ = block.adapt(method, ridge=4)
        z = _unit((residual @ model.axes) * model.scale(30))
        return study.readout_budget.pairs(z)

    for record, actual in results:
        name = record["method"]
        _, cut, strict = study.ct.calibrate(pairs(dev, name))
        expected = study.ct.measure(pairs(held_only, name), weights, cut, strict)
        assert record["cut"] == pytest.approx(cut)
        assert record["strict"] == pytest.approx(strict)
        assert record["genuine"] == len(held) * (views // 2) ** 2
        np.testing.assert_allclose(actual, expected, atol=1e-13, rtol=0)
    rows[0]["log_tar"] += 0.01
    ref.unlink()
    study.metric_study._save(ref, rows)
    with pytest.raises(ValueError, match="replay drift"):
        next(study.evaluate(combined, len(val), weights, panel, 42, 1))


def test_pairing_survives_averaging_over_all_seeds_and_subsets(monkeypatch):
    monkeypatch.setattr(study, "REPS", 11)
    rng = np.random.default_rng(88)
    shape = (8, 4, len(study.ct.MEASURES), 12)
    draws = {name: rng.random(shape) for name in size.METHODS}
    draws["output"][:, :, 0, 0] = 0.5
    draws["spatial"][:, :, 0, 0] = 0.625
    draws["spatial"][:, 0, 0, 0] = [0, 0, 0, 0.125, 0.125, 0.5, 0.5, 0.5]
    rows = {r["method"]: r for r in study.effects("fei", draws)}
    assert len(rows) == 9
    for method in size.METHODS:
        expected = study.ct.summary(draws[method].mean(axis=(0, 1)))
        for key, value in expected.items():
            assert rows[method][key] == pytest.approx(value)
        if method != "spatial":
            diff = draws["spatial"] - draws[method]
            expected = study.ct.summary(diff.mean(axis=(0, 1)))
            for key, value in expected.items():
                assert rows["spatial_minus_" + method][key] == pytest.approx(value)
    r = rows["spatial_minus_output"]
    assert r["spatial_wins"] == 3
    assert r["log_tar_min"] == -0.03125
    assert r["log_tar_max"] == 0.09375
    draws["pool"][1, 3] = np.nan
    with pytest.raises(ValueError, match="invalid paired draws"):
        list(study.effects("fei", draws))
