"""Synthetic held-camera checks. No benchmark images or models."""

import numpy as np
import pytest

from face.studies import camera_scores, pose_nested, pose_unseen, quality_muct
from face.studies.quality_alignment import _unit


def toy(seed):
    return _unit(np.random.default_rng(seed).normal(size=(40, 2, 5, 10)))


@pytest.mark.parametrize("held", range(5))
def test_held_data_cannot_change_fit_or_selection(held):
    x = toy(172)
    fit, val = x[:12], x[12:24]
    extra = {
        key: toy(i)[:12]
        for i, key in enumerate(("flip", "shift", "zoom", "brightness"))
    }
    before = pose_nested._fit(fit, extra, held)
    screen = pose_nested._screen(before, val, held)
    for array in (fit, val, *extra.values()):
        array[:, :, held] = np.nan
    after = pose_nested._fit(fit, extra, held)
    np.testing.assert_array_equal(before[0], after[0])
    for k in before[1]:
        np.testing.assert_array_equal(before[1][k], after[1][k])
    assert screen == pose_nested._screen(after, val, held)
    assert len(screen) == 30


def test_lambda100_matches_old_comparison_in_every_draw():
    x = toy(142)
    extra = {
        key: toy(i) for i, key in enumerate(("flip", "shift", "zoom", "brightness"))
    }
    fit, val, check = np.split(np.arange(40), [12, 24])
    weights = camera_scores._draws(12, 16, 18, 7908, 5)[1]
    held = 3
    fitted = pose_nested._fit(x[fit], {k: v[fit] for k, v in extra.items()}, held)
    screen = pose_nested._screen(fitted, x[val], held)
    for method, cut, stats in pose_unseen.compare(
        x, extra["flip"], fit, val, check, held, weights
    ):
        key = ("flip" if method == "augmented" else method, 100)
        assert screen[key][1] == pytest.approx(cut)
        actual = pose_nested._check(fitted, x[check], held, weights, key, cut)
        np.testing.assert_allclose(actual, stats, atol=1e-13)


def test_joint_selection_uses_four_seed_mean_not_individual_maxima():
    screens = {}
    for i in range(4):
        screens[i] = {
            ("wccn", 1): (0.1, 0),
            ("wccn", 10): (0.2, 0),
            ("flip", 1): (0.6, 0),
            ("flip", 10): (0.3, 0),
            ("zoom", 30): (0.9 if i == 0 else 0.1, 0),
            ("shift", 10): (0.4, 0),
            ("brightness", 1): (0.3, 0),
            ("shift", 300): (0.5, 0),
        }
    _, choice = pose_nested._choose(screens)
    assert choice == {
        "wccn": ("wccn", 10),
        "flip": ("flip", 1),
        "alternative": ("shift", 300),
    }


def test_paired_macro_is_average_before_percentiles():
    rng = np.random.default_rng(4)
    samples = {cam: rng.random((3, 4, 41)) for cam in pose_unseen.CAMERAS}
    _, effects = pose_nested._summaries(samples)
    avg = np.mean(list(samples.values()), axis=0)
    for i, name in ((0, "wccn"), (2, "alternative")):
        row = next(r for r in effects if r["held"] == "mean" and r["rhs"] == name)
        for k, v in quality_muct._summary(avg[1] - avg[i]).items():
            assert row[k] == pytest.approx(v)
