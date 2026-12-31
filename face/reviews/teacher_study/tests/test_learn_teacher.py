"""Synthetic coverage for privileged one-frontal verification."""

import numpy as np
from face.reviews.teacher_study.analysis.cfp import Panel, unit
from face.reviews.teacher_study.analysis.learn_teacher import (
    design,
    fit_heads,
    matrices,
    privileged,
    run,
)
from face.reviews.teacher_study.analysis.transfer import run as transfer
from numpy.testing import assert_allclose


def _panel(n, seed):
    rng = np.random.default_rng(seed)
    latent = rng.normal(size=(n, 1, 16))
    z = unit(latent + 0.75 * rng.normal(size=(n, 14, 16)))
    return Panel(z, rng.uniform(-75, 75, (n, 14)))


def test_teacher_omits_both_student_shots():
    z = _panel(6, 9).z
    targets = privileged(z)
    for f, p in np.ndindex(4, 4):
        gallery = unit(np.delete(z[:, :10], f, axis=1).mean(1))
        probe = unit(np.delete(z[:, 10:], p, axis=1).mean(1))
        assert_allclose(targets[f, p], probe @ gallery.T, atol=1e-14)


def test_fit_moments_remove_both_trial_owners():
    fit = _panel(9, 22)
    z = fit.z
    _, features = design(fit, fit, training=True)
    for i, j in np.ndindex(9, 9):
        other = np.delete(z, sorted({i, j}), axis=0)
        a = unit(other[:, :10].mean(1)) @ z[i, 12]
        b = unit(other[:, 10:].mean(1)) @ z[j, 1]
        cov = ((a - a.mean()) * (b - b.mean())).mean()
        expected = [a.mean(), a.std(), b.mean(), b.std(), cov]
        assert_allclose(features[1, 2, i, j, :5], expected, atol=1e-14)


def test_teacher_only_changes_distilled_heads_and_scoring_is_pairwise():
    fit, data = _panel(20, 45), _panel(10, 63)
    heads = fit_heads(fit, _panel(20, 64))
    _, changed = fit_heads(fit, _panel(20, 65))
    for method in ("hard", "self"):
        assert_allclose(heads[1][method], changed[method])
    for method in ("cross", "cross_swap"):
        assert not np.allclose(heads[1][method], changed[method])

    full = matrices(fit, data, heads)
    partial = matrices(fit, data[[2, 6]], heads)
    for method in full:
        assert_allclose(
            full[method][:, :, 2, 6], partial[method][:, :, 0, 1], atol=1e-13
        )


def test_protocol_matches_transfer_and_paired_counts():
    panel = {"cnn": _panel(474, 3), "vit": _panel(474, 4)}
    rows = run(panel)
    assert len(rows) == 56

    def key(row):
        return row["encoder"], row["rule"], row["denom"]

    baseline = {
        key(r): r
        for r in transfer(panel)
        if r["case"] == "linear" and r["method"] == "baseline"
    }
    hard = {key(r): r for r in rows if r["method"] == "hard"}
    for row in rows:
        ref = baseline[key(row)]
        if row["method"] == "baseline":
            for name in ("threshold", "tp", "fa", "avg_true", "avg_nearest", "margin"):
                assert_allclose(row[name], ref[name], atol=1e-14)
        assert (row["genuine"], row["impostors"]) == (2720, 459680)
        assert row["tp"] - ref["tp"] == row["fixed"] - row["lost"]
        assert (
            row["tp"] - hard[key(row)]["tp"]
            == row["fixed_vs_hard"] - row["lost_vs_hard"]
        )
        if row["rule"] == "roc":
            assert row["fa"] == 459680 // row["denom"]
