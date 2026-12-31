"""Checks for the independent two-photo score audit. No private data required."""

import numpy as np
import pytest

from face.studies import axis_audit as audit
from face.studies import axis_model
from face.studies.axis_intervals import Tail, compare
from face.studies.pose_templates import unit


def panel():
    rng = np.random.default_rng(530)
    images = rng.normal(size=(15, 2, 8, 10))
    geo = np.ones((15, 2, 8, 2))
    geo[..., 1] = rng.normal(size=(15, 2, 8))
    return axis_model.gallery(images, geo), unit(rng.normal(size=(7, 18, 10)))


def test_independent_cohort_moments_and_raw_score_identity():
    g, cohort = panel()
    samples = cohort.reshape(-1, 10) @ g.center.T
    mu, sd, scale = audit.moments(g.center, cohort, "cpu")
    np.testing.assert_allclose(mu.numpy(), samples.mean(0), atol=1e-14)
    np.testing.assert_allclose(sd.numpy(), samples.std(0), atol=1e-14)
    assert scale == pytest.approx(samples.std())
    fixed = 0.07
    stream = iter(audit.matrices(g, "cpu", cohort, fixed))
    for probe in g.queries:
        rows = dict(next(stream) for _ in range(6))
        x, y = (probe @ ref.T for ref in g.photos.transpose(1, 0, 2))
        c = g.similarity
        np.testing.assert_allclose(rows["endpoint_average"], (x + y) / 2, atol=1e-13)
        np.testing.assert_allclose(rows["mean"], (x + y) / np.sqrt(2 + 2 * c), atol=1e-13)
        z = (rows["mean"] - samples.mean(0)) / samples.std(0) * fixed
        np.testing.assert_allclose(rows["z"], z, atol=1e-13)
        np.testing.assert_allclose(rows["z_spread"], z - 0.1 * c, atol=1e-13)
        np.testing.assert_allclose(
            rows["full"], rows["spread"] + (x - y) ** 2 / (2 - 2 * c), atol=1e-13
        )


def test_second_query_cannot_affect_first_query_scores_or_cohort():
    gallery, cohort = panel()
    initial = list(audit.matrices(gallery, "cpu", cohort, 0.08))
    gallery.queries[1:] *= -1
    changed = list(audit.matrices(gallery, "cpu", cohort, 0.08))
    for (k, a), (other, b) in zip(initial[:6], changed[:6], strict=True):
        assert k == other
        np.testing.assert_array_equal(a, b)


def test_narrower_tail_and_impostor_concentration_are_exact():
    rng = np.random.default_rng(767)
    n, count = 121, 4
    data = rng.normal(size=(count, n, n))
    wide = Tail(n, count, 0.1)
    for view in data:
        wide.add(view)
    off = ~np.eye(n, dtype=bool)
    vec = np.sort(data[:, off].ravel())[::-1]
    for rate in (0, 1e-4, 0.01, 0.1):
        t = wide.narrower(rate)
        cutoff = vec[int(rate * len(vec))]
        assert t.cut() == cutoff
        by_column = ((data > cutoff) & off).sum(axis=(0, 1))
        np.testing.assert_array_equal(t.by_template(cutoff), by_column)
        hit = t.genuine > cutoff
        rows = list(audit.risk_rows(t, cutoff, np.arange(n)[::-1], hit))
        assert len(rows) == 5
        assert sum(r["correct"] for r in rows) == hit.sum()
        assert sum(r["fa"] for r in rows) == by_column.sum()
        assert sum(r["impostors"] for r in rows) == len(vec)
        assert rows[0]["fa"] == by_column[-25:].sum()
        record = audit.decisions(t, cutoff, hit)
        assert record["top_fa"] == np.sort(by_column)[-2:].sum()
        assert record["max_fa"] == by_column.max()
        assert record["fix"] == record["broken"] == 0
    with pytest.raises(ValueError, match="narrower"):
        wide.narrower(0.11)


def test_adjusted_interval_extends_pointwise_interval():
    rng = np.random.default_rng(740)
    left, right = Tail(40, 2, 0.04), Tail(40, 2, 0.04)
    for _ in range(2):
        x = rng.normal(size=(40, 40))
        left.add(x)
        right.add(x + np.eye(40))
    regular = compare(left, right, left, right, repeats=100)
    wider = compare(left, right, left, right, repeats=100, alpha=0.025)
    for key in ("roc", "tar", "far"):
        assert (
            wider[key + "_low"]
            <= regular[key + "_low"]
            <= regular[key + "_high"]
            <= wider[key + "_high"]
        )
    with pytest.raises(ValueError, match="alpha"):
        compare(left, right, left, right, repeats=100, alpha=0)
