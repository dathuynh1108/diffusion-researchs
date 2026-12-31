"""Two-view verification geometry and acquisition invariants with synthetic data."""

import numpy as np
import pytest

from face.studies import axis_model as model
from face.studies import axis_study as evaluate
from face.studies import local_study, motion_study, pose_templates


def images(n=13, d=8):
    rng = np.random.default_rng(35)
    x = rng.normal(size=(n, 2, 8, d))
    g = np.ones((n, 2, 8, 2))
    g[..., 1] = [-0.05, 0.06, -0.4, 0.08, -0.6, 0.01, 0.09, 1.0]
    g[:, :, 7, 0] = 0.2
    return x, g


def test_enrollment_requires_different_absolute_offsets_only_in_a():
    x, g = images()
    g[0, 0, :, 1] = [0.1, -0.1] * 4
    g[1, 0, :, 0] = 0.0
    g[:, 1] = 0.0
    r = model.gallery(x, g)
    np.testing.assert_allclose(r.photos, pose_templates.unit(x[2:, 0][:, [5, 4]]))
    np.testing.assert_allclose(r.queries, pose_templates.unit(x[2:, 1]).transpose(1, 0, 2))
    np.testing.assert_allclose((r.center * r.axis).sum(1), 0, atol=1e-14)
    np.testing.assert_allclose((r.center * model.reassign(r)).sum(1), 0, atol=1e-14)


def test_score_reconstructs_endpoint_cosines_and_independent_arc():
    x, g = images()
    gallery = model.gallery(x, g)
    rows = list(model.scores(gallery))
    for i, q in enumerate(gallery.queries):
        actual = dict(rows[8 * i : 8 * (i + 1)])
        a, b = gallery.photos.transpose(1, 0, 2)
        left, right = q @ a.T, q @ b.T
        c = (a * b).sum(1)
        mean = (left + right) / np.sqrt(2 + 2 * c)
        delta = (left - right) ** 2 / (2 - 2 * c)
        np.testing.assert_allclose(actual["best"], np.maximum(left, right), atol=1e-13)
        np.testing.assert_allclose(actual["mean"], mean, atol=1e-13)
        np.testing.assert_allclose(actual["arc"], pose_templates.arcs(q, a, b), atol=1e-13)
        np.testing.assert_allclose(actual["full"], mean + delta - 0.1 * c, atol=1e-13)


def test_swap_invariance_and_query_permutation_equivariance():
    x, g = images()
    a = model.gallery(x, g, kind="random")
    x[:, 0, :2] = x[:, 0, :2][:, ::-1].copy()
    g[:, 0, :2] = g[:, 0, :2][:, ::-1].copy()
    x[:, 1] = x[::-1, 1].copy()
    b = model.gallery(x, g, kind="random")
    for (s, u), (t, v) in zip(
        model.scores(a, full=False), model.scores(b, full=False), strict=True
    ):
        assert s == t
        np.testing.assert_allclose(u, v[::-1], atol=1e-14)


def test_matrix_streaming_preserves_queries_and_diagonal_identity():
    x, g = images(n=10)
    gallery = model.gallery(x, g)
    tails, rank = evaluate.compress(gallery, "cpu", False)
    blocks = np.stack([block.numpy() for block in model.design(gallery, "cpu")])
    m = blocks[..., 1]
    full = m + blocks[..., 2] - 0.1 * blocks[..., 3]
    np.testing.assert_allclose(tails["full"].genuine, full.diagonal(axis1=1, axis2=2))
    np.testing.assert_array_equal(rank["mean"], m.argmax(2) == np.arange(10))
    assert tails["mean"].cut() == pytest.approx(m[:, ~np.eye(10, dtype=bool)].max())


def test_paired_outcomes_keep_person_level_units():
    a = np.array([[1, 1, 0], [0, 1, 0]], bool)
    b = np.array([[0, 1, 1], [1, 0, 1]], bool)
    assert evaluate.changes(a, b) == {
        "correct": 3,
        "fix": 2,
        "broken": 3,
        "labels_better": 1,
        "labels_worse": 1,
    }


def test_multi_budget_selection_matches_standalone_cutoffs_with_ties():
    scores = np.random.default_rng(92).integers(-5, 5, size=(300, 300)).astype(float)
    for f, t in local_study.boundaries(scores).items():
        assert t == motion_study.cutoff(scores, f)
