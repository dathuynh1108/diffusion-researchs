"""Synthetic checks for the within-owner teacher and its shared projection."""

import numpy as np
import pytest
from numpy.testing import assert_allclose, assert_array_equal
from scipy.linalg import block_diag, eigh
from scipy.special import softmax

from face.reviews.teacher_study.analysis.compact_teacher import (
    leading,
    moments,
    projections,
    references,
    solve,
    walk_blocks,
    whitening,
)


@pytest.fixture
def groups():
    rng = np.random.default_rng(941)
    batches = [rng.normal(size=(n, m, 7)) for n, m in [(4, 2), (3, 3), (5, 4)]]
    return [x / np.linalg.norm(x, axis=-1, keepdims=True) for x in batches]


def _cosines(rows):
    z = rows / np.linalg.norm(rows, axis=1, keepdims=True)
    return z @ z.T


def _metric(total, strength):
    mean = np.trace(total) / len(total)
    return strength * total + (1 - strength) * mean * np.eye(len(total))


def test_two_images_alternate_and_full_return_falls_back_to_swap(groups):
    pairs = groups[0]
    kernels = dict(walk_blocks(pairs))
    swap = np.tile([[0, 1], [1, 0]], (len(pairs), 1, 1))
    for name in ("uniform", "one", "two_move", "two_cut", "mix_move", "mix_cut"):
        assert_array_equal(kernels[name], swap)
    assert_array_equal(kernels["two"], 1 - swap)
    for name in ("mix", "half_self"):
        assert_array_equal(kernels[name], np.full_like(swap, 0.5, dtype=float))

    fit = moments([pairs])
    assert_allclose(fit.graphs["two"], fit.total)
    stats = {row["method"]: row for row in fit.returns}
    assert stats["two"]["full_return"] == 2 * len(pairs)
    assert stats["two"]["mean_return"] == 1
    assert stats["mix"]["full_return"] == 0
    assert stats["mix"]["mean_return"] == 0.5


@pytest.mark.parametrize("index", [1, 2])
def test_row_normalization_and_distinct_return_policies(groups, index):
    x = groups[index]
    kernels = dict(walk_blocks(x))
    m = x.shape[1]
    eye = np.eye(m)
    for kernel in kernels.values():
        assert kernel.shape == (len(x), m, m)
        assert np.all(kernel >= 0)
        assert_allclose(kernel.sum(-1), 1)
    for owner, rows in enumerate(x):
        assert_allclose(kernels["uniform"][owner], (1 - eye) / (m - 1))
        logits = rows @ rows.T / 0.07
        np.fill_diagonal(logits, -np.inf)
        one = softmax(logits, axis=1)
        assert_allclose(kernels["one"][owner], one)
        powers = [np.linalg.matrix_power(one, t) for t in range(1, 5)]
        for name, walk in (("two", powers[1]), ("mix", np.mean(powers, axis=0))):
            assert_allclose(kernels[name][owner], walk)
            move = kernels[name + "_move"][owner]
            cut = kernels[name + "_cut"][owner]
            assert_array_equal(np.diag(move), np.zeros(m))
            assert_array_equal(np.diag(cut), np.zeros(m))
            for i, row in enumerate(walk):
                other = eye[i] == 0
                assert_allclose(
                    move[i, other] - row[other], row[i] / (m - 1), atol=1e-15
                )
                assert_allclose(cut[i, other], row[other] / row[other].sum())
            assert not np.allclose(move, cut)


def test_moments_are_row_weighted_symmetric_cross_products(groups):
    x = np.concatenate([person for batch in groups for person in batch])
    fit = moments(groups)
    assert_allclose(fit.total, x.T @ x)
    blocks = [dict(walk_blocks(batch)) for batch in groups]
    assert set(fit.graphs) == {
        "uniform",
        "half_self",
        "one",
        "two",
        "two_cut",
        "two_move",
        "mix",
        "mix_cut",
        "mix_move",
    }
    for name, matrix in fit.graphs.items():
        a = block_diag(*(kernel for batch in blocks for kernel in batch[name]))
        expected = x.T @ ((a + a.T) / 2) @ x
        assert_allclose(matrix, expected, atol=1e-13)
        if name == "one":
            # Ensure the example separates symmetrization from smoothing both views.
            assert not np.allclose(matrix, x.T @ a @ x)
            assert not np.allclose(matrix, (a @ x).T @ (a @ x))
    assert_allclose(2 * fit.graphs["half_self"], fit.total + fit.graphs["uniform"])


def test_largest_algebraic_eigenvalues_in_descending_order():
    skew = np.array([[0, 3, 1], [-3, 0, 0], [-1, 0, 0]])
    values, vectors = leading(np.diag([-20, 1, 4]) + skew, 2)
    assert_allclose(values, [4, 1])
    assert_allclose(abs(vectors), np.eye(3)[:, [2, 1]])


@pytest.mark.parametrize("strength", [0.0, 0.5, 1.0])
def test_generalized_eigenproblem_and_common_scale_invariance(groups, strength):
    fit = moments(groups)
    matrix = fit.graphs["mix_move"]
    metric = _metric(fit.total, strength)
    values, axes = eigh(matrix, metric)
    probes = np.random.default_rng(197).normal(size=(10, len(metric)))
    expected = _cosines(probes @ axes[:, -3:])
    for factor in (1, 19):
        scale = whitening(factor * fit.total, strength)
        assert_allclose(scale, scale.T, atol=1e-12)
        if strength > 0:
            assert_allclose(
                scale @ (factor * metric) @ scale, np.eye(len(metric)), atol=1e-12
            )
        basis = solve(factor * matrix, scale, 3)
        assert_allclose(matrix @ basis, (metric @ basis) * values[::-1][:3], atol=1e-11)
        gram = basis.T @ metric @ basis
        # At zero strength the identity and a scalar whitening give identical scores.
        assert_allclose(gram / gram[0, 0], np.eye(3), atol=1e-12)
        assert_allclose(_cosines(probes @ basis), expected, atol=1e-11)


def test_effective_rank_and_registration_of_controls(groups):
    fit = moments(groups)
    spectrum = np.linalg.eigvalsh(fit.total)
    rank = spectrum.sum() ** 2 / (spectrum @ spectrum)
    assert fit.rank == pytest.approx(rank)
    assert 0 < fit.strength(3) < 1
    assert fit.strength(7) == 0
    heads = {label: (w, s) for label, w, s in projections(fit, 3)}
    expected = {f"{name}_{mode}" for name in fit.graphs for mode in ("rank", "plain")}
    assert set(heads) == expected | {"uniform_fixed", "mix_move_fixed"}
    for label, (basis, strength) in heads.items():
        name, mode = label.rsplit("_", 1)
        target = {"rank": 1 - 3 / rank, "plain": 0, "fixed": 0.5}[mode]
        assert strength == pytest.approx(target)
        _, axes = eigh(fit.graphs[name], _metric(fit.total, target))
        assert_allclose(_cosines(basis), _cosines(axes[:, -3:]), atol=1e-10)


def test_scores_survive_reordering_and_rotation_of_feature_coordinates(groups):
    rng = np.random.default_rng(881)
    q, _ = np.linalg.qr(rng.normal(size=(7, 7)))
    changed = [
        np.stack([rng.permutation(p) @ q for p in g[::-1]]) for g in groups[::-1]
    ]
    probes = rng.normal(size=(13, 7))
    before = {
        name: _cosines(probes @ w) for name, w, _ in projections(moments(groups), 3)
    }
    for name, w, _ in projections(moments(changed), 3):
        assert_allclose(_cosines(probes @ q @ w), before[name], atol=1e-10)


def test_reference_heads_centering_and_owner_size_weights(groups):
    owners = [person for group in groups for person in group]
    x = np.vstack(owners)
    mean = x.mean(axis=0)
    z = x - mean
    between = sum(len(p) * np.outer(p.mean(0) - mean, p.mean(0) - mean) for p in owners)
    within = z.T @ z - between
    refs = {name: (w, offset) for name, w, offset in references(groups, 3)}
    unit = np.eye(x.shape[1])
    for name, target, metric in (
        ("pca_origin", x.T @ x, unit),
        ("pca", z.T @ z, unit),
        ("centroids", between, unit),
        ("lda01", between, within + 0.1 * within.trace() / len(unit) * unit),
        ("lda1", between, within + within.trace() / len(unit) * unit),
    ):
        w, offset = refs[name]
        assert_allclose(offset, 0 if name == "pca_origin" else mean)
        _, axes = eigh(target, metric)
        assert_allclose(
            _cosines((x - offset) @ w),
            _cosines((x - offset) @ axes[:, -3:]),
            atol=1e-10,
        )
    w, offset = refs["wpca"]
    assert_allclose(offset, mean)
    assert_allclose((z @ w).T @ (z @ w), np.eye(3), atol=1e-12)


def test_reject_undefined_walk_metric_and_width(groups):
    with pytest.raises(ValueError, match="at least two"):
        list(walk_blocks(groups[0][:, :1]))
    for strength in (-0.01, 1.01, np.nan):
        with pytest.raises(ValueError, match="strength"):
            whitening(np.eye(3), strength)
    with pytest.raises(ValueError, match="positive definite"):
        whitening(np.diag([1, 0]), 1)
    for width in (0, 4):
        with pytest.raises(ValueError, match="width"):
            solve(np.eye(3), np.eye(3), width)
