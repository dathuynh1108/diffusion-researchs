"""Regression, intervention, cross-series isolation and decision tests."""

import numpy as np

from face.studies.local_turn import (
    ENROLL,
    QUERIES,
    cases,
    design,
    fit,
    interpolate,
    matched_residual,
    outcomes,
    templates,
)
from face.studies.pose_templates import unit


def test_exact_slopes_and_other_person_mean_exclude_recipient():
    rng = np.random.default_rng(441)
    center = rng.normal(size=(6, 7))
    slopes = rng.normal(size=(6, 2, 7))
    enrollment = center[:, None] + design(ENROLL / 60) @ slopes
    observed, personal, others = fit(enrollment)
    np.testing.assert_allclose(observed, center, atol=1e-14)
    np.testing.assert_allclose(personal, slopes, atol=1e-14)
    for i in range(len(center)):
        np.testing.assert_allclose(others[i], np.delete(slopes, i, axis=0).mean(0))
    enrollment[1] += rng.normal(size=(5, 7))
    np.testing.assert_allclose(fit(enrollment)[2][1], others[1])


def test_wrong_directions_preserve_norm_and_angle_to_shared_prediction():
    rng = np.random.default_rng(442)
    base, own = rng.normal(size=(2, 10, 25))
    donor = rng.normal(size=(5, 10, 25))
    adjusted = matched_residual(base, own, donor)
    for row in adjusted:
        np.testing.assert_allclose(np.linalg.norm(row, axis=1), np.linalg.norm(own, axis=1))
        np.testing.assert_allclose((base * row).sum(1), (base * own).sum(1), atol=1e-13)
        np.testing.assert_allclose(
            (unit(base + row) * unit(base)).sum(1),
            (unit(base + own) * unit(base)).sum(1),
            atol=1e-13,
        )


def test_local_brackets_clipping_and_frontal_placebo_isolation():
    rng = np.random.default_rng(443)
    z = unit(rng.normal(size=(6, 5, 17)))
    np.testing.assert_allclose(interpolate(z, -45), unit(z[:, 0] + z[:, 1]))
    np.testing.assert_allclose(interpolate(z, 15), unit(z[:, 2] + z[:, 3]))
    for wide in (False, True):
        np.testing.assert_allclose(interpolate(z, 90, wide), z[:, -1])
    a = templates(z, -15, unit(rng.normal(size=(6, 17))))
    b = templates(z, -15, unit(rng.normal(size=(6, 17))))
    assert not np.allclose(a["same_angle"], b["same_angle"])
    for name in set(a) - {"same_angle"}:
        np.testing.assert_allclose(a[name], b[name])
    assert a["wrong_person"].shape == (5, 6, 17)
    np.testing.assert_allclose(a["personal"], a["personal_clipped"])


def test_disjoint_pan_and_correct_source_in_each_direction():
    assert not set(ENROLL) & set(QUERIES)
    z = unit(np.random.default_rng(444).normal(size=(15, 2, 13, 7)))
    rows = list(cases(z))
    assert len(rows) == 2 * len(QUERIES)
    for s, angle, matrices in rows:
        enrollment = z[:, s][:, (ENROLL + 90) // 15]
        gallery = unit(enrollment.mean(axis=1))
        query = z[:, 1 - s, (angle + 90) // 15]
        np.testing.assert_allclose(matrices["mean"][0], query @ gallery.T)
        x, positions = angle / 60, ENROLL / 60
        weights = 0.2 + x * positions / 2.5 + (abs(x) - 0.6) * (abs(positions) - 0.6) / 0.7
        explicit = unit(weights @ enrollment)
        np.testing.assert_allclose(matrices["personal"][0], query @ explicit.T, atol=1e-13)


def test_matched_counts_per_assignment_and_strict_ties():
    z = np.stack([np.eye(11), np.ones((11, 11))])[:, None]
    people, fa, budget = outcomes(z)
    assert budget == 1 and fa.tolist() == [0, 0]
    np.testing.assert_allclose(people[:, 0], (1 + 1 / 11) / 2)
    np.testing.assert_allclose(people[:, 3:], 0.5)
    # With distinct impostor scores, each roster spends the same 1% budget.
    values = np.random.default_rng(445).normal(size=(4, 3, 11, 11))
    _, fa, budget = outcomes(values)
    assert budget == 3 and np.all(fa == budget)
