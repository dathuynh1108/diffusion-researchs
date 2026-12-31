"""Synthetic controls and protocol checks for the cross-fitted graph filter."""

import numpy as np
from face.reviews.teacher_study.analysis.cfp import Panel, unit
from face.reviews.teacher_study.analysis.learn_diffusion import (
    GAINS,
    _features,
    _fit,
    _neighbors,
    _scores,
    run,
)
from face.reviews.teacher_study.analysis.transfer import run as transfer
from numpy.testing import assert_allclose, assert_array_equal


def _synthetic() -> np.ndarray:
    """Five visible groups, each with a distinct, orthogonal profile offset."""
    rng = np.random.default_rng(931)
    n = 474
    groups = np.eye(5)[np.arange(n) % 5]
    z = np.zeros((n, 14, 50))
    z[:, :, :5] = groups[:, None]
    z[:, :, 10:] = unit(rng.normal(size=(n, 1, 40))) * 1.25
    z[:, 10:, 5:10] = groups[:, None] * 1.5
    return unit(z + rng.normal(0, 0.15, z.shape))


def test_verification_protocol_and_synthetic_positive_control():
    z = _synthetic()
    panel = {"synthetic": Panel(z, np.full(z.shape[:2], np.nan))}
    rows = run(panel)
    assert len(rows) == 32
    old = {
        (r["rule"], r["denom"]): r
        for r in transfer(panel)
        if r["case"] == "linear" and r["method"] == "baseline"
    }
    for row in rows:
        assert all(np.isscalar(value) for value in row.values())
        assert (row["genuine"], row["impostors"]) == (2720, 459680)
        ref = old[row["rule"], row["denom"]]
        assert row["tp"] - ref["tp"] == row["fixed"] - row["lost"]
        assert row["fa"] - ref["fa"] == row["new_fa"] - row["removed_fa"]
        if row["rule"] == "roc":
            assert row["fa"] == 459680 // row["denom"]
        if row["method"] == "baseline":
            for key in ("tp", "fa", "threshold", "avg_true", "avg_nearest", "margin"):
                assert_allclose(row[key], ref[key], atol=1e-14)
        if row["method"] in ("one_hop", "wide"):
            assert row["hop2_gain"] == row["hop3_gain"] == 0
    strict = {
        r["method"]: r["tp"] for r in rows if r["rule"] == "roc" and r["denom"] == 10000
    }
    assert strict["diffusion"] > max(
        strict[m] for m in ("one_hop", "wide", "shuffled", "wrong_owner", "baseline")
    )


def test_dictionary_is_inductive_and_tangent():
    z = _synthetic()
    fit = z[:100]
    x = z[100:110, :4].swapaxes(0, 1)
    features = _features(fit, x)
    for name, values in _features(fit, x[:, :1]).items():
        assert_allclose(values, features[name][:, :, :1], atol=1e-14)
        assert_allclose((features[name] * x).sum(-1), 0, atol=1e-14)
    for control in ("shuffled", "outside"):
        assert_allclose(features[control][:2], features["one_hop"])
        assert not np.allclose(features[control][2:], features["diffusion"][2:])

    gains = _fit(fit)
    altered = fit.copy()
    altered[:, 12:] *= -1
    for name, values in _fit(altered).items():
        assert_array_equal(values, gains[name])
        assert len(values) <= len(GAINS)
    scores = _scores(z[100:110], fit, gains)
    changed = z[100:110].copy()
    changed[:, 4:10] *= -1
    changed[-1, 10:] *= -1
    for name, values in _scores(changed, fit, gains).items():
        assert_array_equal(values[:, :, :-1], scores[name][:, :, :-1])
        assert_array_equal(values[:, :, -1], -scores[name][:, :, -1])


def test_weights_and_strict_threshold_with_ties():
    sim = np.zeros((10, 10))
    np.fill_diagonal(sim, -np.inf)
    weights = _neighbors(sim, 8)
    assert_allclose(weights.sum(-1), 1)
    assert_allclose(weights.diagonal(), 0)
    assert_array_equal((weights > 0).sum(-1), 8)
    x, p = np.eye(2)
    z = np.tile(x, (474, 14, 1))
    z[:, 10:] = p
    for row in run({"tied": Panel(z, np.zeros(z.shape[:2]))}):
        assert row["tp"] == row["fa"] == 0
        assert row["entry_gain"] == row["hop2_gain"] == row["hop3_gain"] == 0


def test_coefficients_against_explicit_out_of_fold_least_squares():
    fit = _synthetic()[:100]
    rows = []
    labels = []
    for i in range(0, 100, 20):
        held = fit[i : i + 20]
        anchors = held[:, :4].swapaxes(0, 1)
        target = held[:, 10:12].mean(1)
        residual = target - (anchors * target).sum(-1, keepdims=True) * anchors
        dictionary = np.concatenate([fit[:i], fit[i + 20 :]])
        design = _features(dictionary, anchors)["diffusion"]
        rows.append(design.reshape(4, -1).T)
        labels.append(residual.ravel())
    rows.append(np.sqrt(400 * 0.001) * np.eye(4))
    labels.append(np.zeros(4))
    expected, *_ = np.linalg.lstsq(np.vstack(rows), np.concatenate(labels), rcond=None)
    assert_allclose(_fit(fit)["diffusion"], expected, atol=1e-12)
