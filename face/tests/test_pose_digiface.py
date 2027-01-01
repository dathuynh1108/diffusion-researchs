"""Dense tests of the single-pass Part 5 transfer and tuning protocol."""

import numpy as np
import pytest

from face.studies import image_verify, pose_transfer
from face.studies import pose_digiface as study


def _unit(z):
    return z / np.linalg.norm(z, axis=-1, keepdims=True)


def _panel(n, seed):
    rng = np.random.default_rng(seed)
    x = rng.normal(size=(n, 8, 16)) + rng.normal(size=(n, 1, 16))
    return _unit(x), _unit(x + rng.normal(size=x.shape))


def _pairs(z, w):
    n, v, d = z.shape
    flat = _unit(z.astype(float)).reshape(-1, d)
    i, j = np.triu_indices(n * v, 1)
    scores = (flat @ flat.T)[i, j]
    a, b = i // v, j // v
    same = a == b
    pos = np.repeat(scores[same], w[a[same]])
    neg = np.repeat(scores[~same], (w[a] * w[b])[~same])
    return pos, np.sort(neg)


def _area(pos, neg):
    rank = len(neg) - np.searchsorted(neg, pos, side="left")
    return np.mean(-np.log10(np.clip(1000 * rank / len(neg), 0.1, 1)))


def test_validation_uses_only_first_69_reflections_and_matches_dense_ranks():
    x, flip = _panel(88, 533)
    flip[69:] = np.nan
    fit, cal = study._development((x, flip))
    for value, ref in zip(fit, (x, flip), strict=True):
        assert value.shape == (69, 2, 4, 16)
        np.testing.assert_array_equal(value.reshape(69, 8, 16), ref[:69])
    np.testing.assert_allclose(cal, x[69:])
    expected = dict(pose_transfer.heads(*fit, False))
    rows = list(study._validation((x, flip)))
    assert len(rows) == 14
    for method, a, area in rows:
        if a == 100:
            pairs = _pairs(expected[method].encode(cal), np.ones(len(cal), int))
            assert area == pytest.approx(_area(*pairs))
    with pytest.raises(ValueError):
        study._development((x[:, :7], flip[:, :7]))


def test_all_methods_match_direct_transferred_counts_and_paired_draws():
    val = _panel(89, 273)
    test = _panel(21, 11)[0]
    fit, cal = study._development(val)
    models = dict(pose_transfer.heads(*fit, False))
    centered = fit[0] - fit[0].mean(axis=(1, 2), keepdims=True)
    covariance = np.cov(centered.reshape(-1, 16).T)
    models["wccn_tuned"] = pose_transfer.head(
        covariance / np.trace(covariance), fit[0].mean(axis=(0, 1, 2)), 10
    )
    models["augmented_tuned"] = models["augmented"]
    selected = {"wccn": 10, "augmented": 100}
    draws = image_verify._draws(len(cal), len(test), 8, 7847, 8)
    rows = list(study._evaluate(val, test, selected, draws))
    assert {r[0] for r in rows} == {*study.FIXED, "augmented_tuned", "wccn_tuned"}
    for method, _, point, area in rows:
        head = models[method]
        _, cal_neg = _pairs(head.encode(cal), draws[0][0])
        for i, w in enumerate(draws[1]):
            pos, neg = _pairs(head.encode(test), w)
            assert area[i] == pytest.approx(_area(pos, neg))
            if i == 0:
                for d in (1000, 10000):
                    cut = cal_neg[-1 - len(cal_neg) // d]
                    assert point[f"threshold_{d}"] == pytest.approx(cut)
                    assert point[f"far_{d}"] == np.mean(neg > cut)
                    assert point[f"tar_{d}"] == np.mean(pos > cut)
                    assert point[f"roc_{d}"] == np.mean(pos > neg[-1 - len(neg) // d])


def test_calibration_locks_common_strength_per_method_before_test(monkeypatch):
    class Inputs:
        def __init__(self, seed):
            self.seed = seed

        def __getitem__(self, i):
            assert i == 0
            return self.seed

    def lookup(_, seed, panel):
        assert panel == "part5"
        return Inputs(seed)

    def grid(seed):
        for a in study.pose_diffuse.GRID:
            yield "wccn", a, 0.9 if a == 30 and seed < 45 else 0.4
            yield "augmented", a, 0.75 if a in (1, 1000) else 0.2

    monkeypatch.setattr(study.quality_limit, "panel_data", lookup)
    monkeypatch.setattr(study, "_validation", grid)
    rows, selected = study.screen(None)
    assert selected == {"wccn": 30, "augmented": 1}
    assert len(rows) == 70
    assert sum(r["selected"] for r in rows) == 10
    assert all(r["selected"] == (r["strength"] == selected[r["method"]]) for r in rows)


def test_effects_share_resampled_people_across_seeds_and_methods():
    rng = np.random.default_rng(901)
    areas = {
        m: rng.random((4, 101)) for m in (*study.FIXED, "wccn_tuned", "augmented_tuned")
    }
    delta = areas["augmented"] - areas["wccn"]
    row = next(study._effects(areas))
    assert row["positive"] == np.sum(delta[:, 0] > 0)
    assert row["delta"] == pytest.approx(delta[:, 0].mean())
    np.testing.assert_allclose(
        [row["lo"], row["hi"]], np.quantile(delta[:, 1:].mean(0), (0.025, 0.975))
    )
