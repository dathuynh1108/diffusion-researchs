"""Independent checks of two established secondary scores for frozen features."""

import numpy as np
import pytest

from face.studies import axis_model, axis_prior
from face.studies.pose_templates import unit


def test_moment_and_log_ratio_against_scaled_bessel():
    special = pytest.importorskip("scipy.special")
    kappa = axis_prior.moment([0.4, 0.53], 512)
    rho = special.ive(256, kappa) / special.ive(255, kappa)
    assert rho**2 == pytest.approx(0.465, abs=1e-12)
    model = axis_prior.PSDA(kappa, 512)
    x = np.linspace(32, 3 * kappa, 4001)
    exact = x + np.log(special.ive(255, x)) - 255 * np.log(x / 2) + special.gammaln(256)
    np.testing.assert_allclose(model.log_ratio(x), exact, atol=1e-8, rtol=0)
    assert model.log_ratio(0) == 0
    with pytest.raises(ValueError, match="concentration"):
        axis_prior.moment([-0.1, 0.1], 512)


def test_likelihood_and_line_use_untruncated_vector_sums():
    rng = np.random.default_rng(93)
    a, b = unit(rng.normal(size=(2, 11, 512)))
    q = unit(rng.normal(size=(131, 512)))
    r = np.sqrt((1 + (a * b).sum(-1)) / 2)
    m, d = q @ unit(a + b).T, q @ unit(a - b).T
    kappa = 245.3
    model = axis_prior.PSDA(kappa, 512)
    result = model.score(m, r)
    for i in (0, 127, 128, 130):

        def log_z(v):
            return axis_prior.partition(kappa * np.linalg.norm(v, axis=-1), 512)[0]

        direct = log_z(a + b + q[i]) - log_z(a + b) - log_z(q[i])
        np.testing.assert_allclose(result[i], direct, atol=1e-8, rtol=0)
        diff = q[i] - a
        t = (diff * (b - a)).sum(1) / ((b - a) ** 2).sum(1)
        expected = -((diff - t[:, None] * (b - a)) ** 2).sum(1)
        np.testing.assert_allclose(axis_prior.line(m[i], d[i], r), expected, atol=1e-13)
    # Projection outside the segment is allowed.
    np.testing.assert_allclose(axis_prior.line(0, 1, 0.8), -0.64)


def test_same_controls_and_transferred_cutoffs_as_axis_study():
    rng = np.random.default_rng(51)
    model = axis_prior.PSDA(100, 512)

    def sample(n):
        x = rng.normal(size=(n, 2, 8, 512))
        g = rng.random((n, 2, 8, 2))
        g[:, 0, :, 0] = 0.9
        g[:, 1, :, 0] = 0  # All query landmark detections fail
        group = axis_model.gallery(x, g)
        tails = axis_prior.measure(group, model)
        for index, (name, matrix) in enumerate(axis_model.scores(group, full=False)):
            np.testing.assert_allclose(tails[name].genuine[index // 3], matrix.diagonal())
        return tails

    cal, test = sample(9), sample(13)
    rows = list(axis_prior.report(cal, test))
    assert len(rows) == 10
    for row in rows:
        name = row["method"]
        expected = (cal if row["rule"] == "cal" else test)[name].cut()
        assert row["queries"] == 8 * 13 and row["cut"] == expected
        assert row["correct"] == (test[name].genuine > expected).sum()
    index = {(r["method"], r["rule"]): r for r in rows}
    contrasts = list(axis_prior.paired(cal, test, repeats=30))
    assert len(contrasts) == 3
    for contrast in contrasts:
        for metric, rule, key in (
            ("roc", "roc", "tar"),
            ("tar", "cal", "tar"),
            ("far", "cal", "far"),
        ):
            ours = index[contrast["method"], rule][key]
            base = index[contrast["reference"], rule][key]
            assert contrast[metric + "_change"] == pytest.approx(ours - base)
            assert contrast[metric + "_low"] <= contrast[metric + "_high"]
