"""Synthetic checks for frozen pose correction, with no external files."""

import numpy as np
from face.reviews.teacher_study.analysis.cfp import Panel, unit
from face.reviews.teacher_study.analysis.cfp import scores as cfp_scores
from face.reviews.teacher_study.analysis.learn_pose import (
    fit_metrics,
    oas,
    run,
    scores,
    validation_scores,
)
from face.reviews.teacher_study.analysis.transfer import run as transfer
from numpy.testing import assert_allclose


def test_inverse_square_root_and_zero_variation():
    x = np.zeros((100, 8))
    matrix, alpha = oas(x, 99)
    assert alpha == 1
    assert_allclose(matrix, np.eye(8))
    x[:, 0] = np.linspace(-1, 1, len(x))
    matrix, alpha = oas(x, 99)
    assert 0 < alpha < 1
    cov = x.T @ x / 99
    shrunk = (1 - alpha) * cov + alpha * np.trace(cov) / 8 * np.eye(8)
    assert_allclose(matrix @ shrunk @ matrix, np.eye(8), atol=1e-12)
    assert matrix[0, 0] < matrix[1, 1]


def test_recover_known_nuisance_on_new_owners():
    rng = np.random.default_rng(829)
    centers = unit(rng.normal(size=(160, 1, 14)))
    centers[:, :, 0] = 0
    z = np.broadcast_to(centers, (160, 14, 14)).copy()
    z[:, 10:, 0] = rng.normal(size=(160, 1))
    z = unit(z)
    models = fit_metrics(z[:100])
    old = scores(models["midpoint"].apply(z[100:]))["1F"]
    new = scores(models["pose"].apply(z[100:]))["1F"]
    assert (
        np.diagonal(new, axis1=-2, axis2=-1).mean()
        > np.diagonal(old, axis1=-2, axis2=-1).mean() + 0.1
    )
    query = models["pose"].apply(z[100:101])
    assert_allclose(query, models["pose"].apply(z[100:])[:1], atol=1e-13)


def test_protocol_parity_role_centering_and_paired_counts():
    rng = np.random.default_rng(1938)
    z = unit(rng.normal(size=(474, 1, 12)) + rng.normal(size=(474, 14, 12)))
    views = Panel(z, np.zeros(z.shape[:2]))
    metrics = fit_metrics(z[:100])
    repeated = validation_scores(views[:100], views[304:])
    assert_allclose(repeated["baseline"], scores(z[304:])["1F"])
    for key in ("midpoint", "pose", "within"):
        assert_allclose(repeated[key], scores(metrics[key].apply(z[304:]))["1F"])
    fp = cfp_scores(views[:100], views[304:], "profile")[0]
    assert_allclose(scores(z[304:])["FP"], fp["M"], atol=1e-12)
    assert_allclose(
        scores(metrics["role"].apply(z[304:]))["FP"], fp["role"], atol=1e-12
    )
    xy = metrics["midpoint"].center
    assert_allclose(xy[0], -xy[-1], atol=1e-14)
    panel = {"fake": views}
    refs = {
        (r["rule"], r["denom"]): r
        for r in transfer(panel)
        if r["case"] == "linear" and r["method"] == "baseline"
    }
    rows = run(panel)
    assert len(rows) == 56
    raw = {(r["case"], r["rule"], r["denom"]): r for r in rows if r["method"] == "raw"}
    for r in rows:
        base = raw[r["case"], r["rule"], r["denom"]]
        if r["case"] == "1F":
            ref = refs[r["rule"], r["denom"]]
            for k in ("tp", "fa", "threshold", "margin"):
                assert_allclose(base[k], ref[k], atol=1e-12)
        assert r["genuine"] == (2720 if r["case"] == "1F" else 2040)
        assert r["impostors"] == 169 * r["genuine"]
        assert r["fixed"] - r["lost"] == r["tp"] - base["tp"]
        assert r["new_fa"] - r["removed_fa"] == r["fa"] - base["fa"]
