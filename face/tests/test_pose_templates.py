"""Independent geometric and held-out threshold checks."""

import numpy as np
import pytest

from face.studies import pose_templates as templates


def test_short_arc_matches_dense_sweep_including_endpoints():
    u, v = np.eye(3)[:2]
    q = templates.unit(np.array([[1, 2, 3], [2, -1, 4], [-1, -2, 0], [0, 0, 1]], float))
    theta = np.linspace(0, np.pi / 2, 50001)
    points = np.outer(np.cos(theta), u) + np.outer(np.sin(theta), v)
    expected = (q @ points.T).max(1)
    actual = templates.arcs(q, np.stack([u, u]), np.stack([v, u]))
    np.testing.assert_allclose(actual[:, 0], expected, atol=2e-10, rtol=0)
    np.testing.assert_allclose(actual[:, 1], q @ u)
    with pytest.raises(ValueError, match="Antipodal"):
        templates.arcs(q, u[None], -u[None])


def test_affine_matches_least_squares_even_with_repeated_references():
    rng = np.random.default_rng(12)
    q = templates.unit(rng.standard_normal((5, 8)))
    refs = templates.unit(rng.standard_normal((3, 4, 8)))
    refs[1, 2:] = refs[1, 0]
    refs[2, :] = refs[2, 0]
    expected = []
    for group in refs:
        basis = (group[1:] - group[0]).T
        delta = (q - group[0]).T
        beta = np.linalg.lstsq(basis, delta, rcond=None)[0]
        expected.append(-np.sum((delta - basis @ beta) ** 2, axis=0))
    np.testing.assert_allclose(templates.affine(q, refs), np.stack(expected, axis=1), atol=1e-12)


def test_leave_one_fold_out_and_frozen_threshold_ties():
    front, mixed = ("profile", "FFFF", "mean"), ("profile", "FFPP", "mean")
    panels = [{front: np.full((4, 4), 0.2), mixed: np.full((4, 4), 0.5)} for _ in range(10)]
    # These impostors must not change their own cutoff. Ties at the boundary fail.
    test = panels[0][mixed]
    test[:] = 0.8
    np.fill_diagonal(test, [0.2, 0.4, 0.5, 0.8])
    rows = templates.decisions(panels)
    row = next(r for r in rows if r["fold"] == 1 and r["roster"] == "FFPP")
    assert row["threshold"] == np.nextafter(0.5, np.inf)
    assert row["frozen_threshold"] == np.nextafter(0.2, np.inf)
    assert (row["true_accepts"], row["frozen_true"], row["false_accepts"]) == (1, 3, 12)
    assert row["correct"] == 0.25
    assert templates.first_cut([np.arange(100, dtype=float)]) == np.nextafter(98.0, np.inf)
    report = next(r for r in templates.summarize(rows) if r["roster"] == "FFPP")
    assert report["tar"] == 1 / 40 and report["far"] == 12 / 120
