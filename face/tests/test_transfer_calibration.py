"""Synthetic tests for camera and identity exclusion during threshold fitting."""

import numpy as np
import pytest

from face.studies import camera_scores, pose_nested, pose_transfer
from face.studies import transfer_calibration as cal
from face.studies.quality_alignment import _unit


def test_development_indices_only(tmp_path, monkeypatch):
    dev = camera_scores.split(np.arange(276))[0]

    class Access:
        def __init__(self, allowed):
            self.allowed = allowed

        def __getitem__(self, index):
            np.testing.assert_array_equal(index, self.allowed)
            return index[:, None]

    monkeypatch.setattr(cal.camera_study, "_panel", lambda *_: Access(dev))
    monkeypatch.setattr(cal.np, "load", lambda *a, **k: Access(dev[:69]))
    train, flip, val = cal.development(tmp_path, 42)
    np.testing.assert_array_equal(train, flip)
    np.testing.assert_array_equal(val[:, 0], dev[69:])
    tested = []
    for calibration, evaluation in cal.folds(len(val)):
        tested.extend(evaluation)
        assert len(calibration) == 46 and len(evaluation) == 23
        assert set(calibration).isdisjoint(evaluation)
    assert sorted(tested) == list(range(69))


@pytest.mark.parametrize("held", [0, 2, 4])
def test_fixed_lambda_matches_nested_scores_and_quantile(held):
    train, flip, val = _unit(np.random.default_rng(49).normal(size=(3, 27, 2, 5, 12)))
    keep = np.arange(5) != held
    heads = cal.fit(train[:, :, keep], flip[:, :, keep])
    extras = {key: flip for key in ("flip", "shift", "zoom", "brightness")}
    center, scatters = pose_nested._fit(train, extras, held)
    for method in ("wccn", "flip"):
        learned = pose_transfer.head(scatters[method], center, 100)
        for seen in (True, False):
            expected = pose_nested._pairs(learned, val, held, validation=seen)
            actual = (
                cal.pairs(heads[method], val[:, :, keep])
                if seen
                else cal.pairs(heads[method], val, held)
            )
            np.testing.assert_allclose(actual, expected, atol=1e-13)
            cut = cal.cutoff(cal.negatives(actual))
            w = np.ones((1, len(val)), dtype=np.int64)
            assert cut == pytest.approx(camera_scores._calibrate(expected, w)[0])
            ref = camera_scores._stratum(expected, w, np.array([cut]))
            assert cal.rates(actual, cut) == pytest.approx(
                (ref["tar"][0], ref["fmr"][0])
            )


def test_outer_camera_and_scored_owners_cannot_change_calibration():
    rng = np.random.default_rng(123)
    train, flip, val = _unit(rng.normal(size=(3, 21, 2, 5, 7)))
    held = 2
    before = list(cal.evaluate(train, flip, val, held))
    train[:, :, held] = np.nan
    flip[:, :, held] = np.nan
    val[:, :, held] = _unit(rng.normal(size=val[:, :, held].shape))
    after = list(cal.evaluate(train, flip, val, held))
    _, first_test = next(cal.folds(len(val)))
    val[first_test] = _unit(rng.normal(size=val[first_test].shape))
    changed = list(cal.evaluate(train, flip, val, held))
    for (_, old, _), (_, new, _), (_, other, _) in zip(
        before, after, changed, strict=True
    ):
        assert [row["cut"] for row in old] == [row["cut"] for row in new]
        n = len(old) // 3
        assert [row["cut"] for row in old[:n]] == [row["cut"] for row in other[:n]]


def test_unfitted_cosines_cancel_duplicate_inner_weights_and_drift_decomposes():
    x = _unit(np.random.default_rng(1).normal(size=(46, 2, 4, 7)))
    cuts = cal.thresholds(None, [None] * 4, x)
    assert cuts["standard"] == cuts["oof_pool"]
    assert cuts["standard"] == pytest.approx(cuts["oof_shift"])
    assert cuts["seen_max"] == cuts["oof_max"]
    seen, held = cal.pairs(None, x), cal.pairs(None, x, 0)
    row = cal.diagnostic(seen, held)
    assert row["delta_q"] == pytest.approx(
        row["location"] + row["scale"] + row["shape"]
    )
    assert (seen.shape[-1], held.shape[-1]) == (12, 6)


def test_boundary_ties_are_rejected():
    scores = np.ones((12, 12, 8))
    cut = cal.cutoff(cal.negatives(scores))
    assert cal.rates(scores, cut) == (0.0, 0.0)
