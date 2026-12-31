"""Small fixtures for the signed-view experiment. No models or private data required."""

import numpy as np
import pytest

from face.studies import motion_order as order
from face.studies import motion_replica as replica
from face.studies import motion_sides as sides
from face.studies import motion_study as study
from face.studies import motion_templates as mt
from face.studies import motion_transfer as transfer


def fixture(n=8, seed=42):
    rng = np.random.default_rng(seed)
    x = rng.normal(size=(n, 2, 8, 7))
    g = rng.uniform(0.51, 0.95, size=(n, 2, 8, 2))
    g[..., 1] -= 0.7
    return x, g


def panel(n=8, seed=42):
    x, g = fixture(n, seed)
    keep, idx = mt.extremes(g)
    return mt.templates(x, g, idx, keep)


def test_extreme_selection_excludes_failed_and_flat_offsets_per_half():
    _, g = fixture()
    g[0, 0, :, 0] = 0
    g[1, 1, :, 1] = 0
    g[2, 0, 0] = (0.49, 1e5)
    g[2, 0, 1] = (0.50, -0.29)
    g[2, 0, 2] = (0.51, 0.30)
    keep, idx = mt.extremes(g)
    assert keep.tolist() == [False, False] + [True] * 6
    assert idx[2, 0].tolist() == [1, 2]
    g[:, 1] = g[:, 1, ::-1].copy()
    _, other = mt.extremes(g)
    np.testing.assert_array_equal(idx[:, 0], other[:, 0])


def test_control_images_are_disjoint_from_both_pairs():
    x, g = fixture()
    keep, idx = mt.extremes(g)
    static = order.unused(x, idx)
    t = mt.templates(x, g, idx, keep)
    for i in range(len(x)):
        for j in range(2):
            x[i, j, idx[i, j]] *= -1
    np.testing.assert_allclose(static, order.unused(x, idx))
    np.testing.assert_allclose(-t.center, mt.templates(x, g, idx, keep).center)
    np.testing.assert_allclose((t.center * t.direction).sum(2), 0, atol=1e-14)


def test_swapping_images_negates_signed_term_only():
    x, g = fixture()
    keep, idx = mt.extremes(g)
    left = replica.variants(mt.templates(x, g, idx, keep))
    idx[:, 1] = idx[:, 1, ::-1].copy()
    right = replica.variants(mt.templates(x, g, idx, keep))
    for name in ("mean", "all_eight", "order_free_010"):
        np.testing.assert_allclose(left[name], right[name])
    np.testing.assert_allclose(left["signed_010"], right["reversed_010"])
    np.testing.assert_allclose(left["signed_only"], -right["signed_only"])


@pytest.mark.parametrize("size", [2, 3, 10, 17])
def test_wrong_people_do_not_include_self(size):
    x = np.ones((size, 3))
    perm = mt.donors(x)
    assert sorted(perm) == list(range(size))
    assert (perm != np.arange(size)).all()
    assert (order.nearest_wrong(np.ones((size, 2, 3))) != np.arange(size)).all()


def test_shared_prediction_does_not_use_the_other_half_or_test_direction():
    train, t = panel(), panel(seed=99)
    first = mt.shared(train, t)
    t.direction *= 5
    t.center[:, 0] *= -1
    t.geometry[:, 0] = 0
    np.testing.assert_allclose(first[:, 1], mt.shared(train, t)[:, 1])


def test_cutoff_strict_boundary_and_fit_tie_break():
    score = np.array([[0.6, 0.5, 0.5], [0.7, 0.9, 0.1], [0.5, 0.1, 0.4]])
    cut = study.cutoff(score, far=0.4)
    assert cut == 0.5
    counts = study.verification(score, score, cut, cut)
    assert (counts["fa"], counts["ta"], counts["fixed"], counts["broken"]) == (1, 2, 0, 0)
    assert study.fit_weight(score, np.zeros_like(score))[0] == 0
    with pytest.raises(ValueError):
        study.cutoff(score, far=1)


def test_proximity_does_not_imply_even_odds():
    scores = np.array([[0.41, 0.409], [0.409, 0.41]])
    row = study.identification(-scores, scores)
    assert row["close"] == row["close_mean_hits"] == row["close_loss"] == 4
    assert row["close_gain"] == row["hits"] == 0


def test_genuine_and_impostor_flips_are_separate():
    base = np.array([[1.0, 0.1], [0.7, 0.2]])
    row = study.verification(1 - base, base, 0.5, 0.5)
    assert [row[k] for k in ("fixed", "broken", "added_fa", "removed_fa")] == [1, 1, 1, 1]


@pytest.mark.parametrize("degree", [1, 2])
def test_order_reversal_hidden_from_both_decoders(degree):
    t = panel()
    fit = panel(seed=21)
    predict = order.learn_order(fit, degree)
    ref = panel(seed=32).center
    first = order.compare(fit, t, ref, predict)
    t.direction[:, 1] *= -1
    t.geometry[:, 1] *= 0
    second = order.compare(fit, t, ref, predict)
    for method, margin in first.items():
        np.testing.assert_allclose(margin, -second[method])
        np.testing.assert_allclose(order.correct(margin) + order.correct(second[method]), 1)


def test_shared_kernel_equals_explicit_bilinear_features():
    t = panel()
    m, d = t.center[:, 1], t.direction[:, 1]
    explicit = np.concatenate([d, (m[:, :, None] * d[:, None, :]).reshape(len(m), -1)], axis=1)
    np.testing.assert_allclose(explicit @ explicit.T, order.kernel(m, d, m, d), atol=1e-14)


def test_order_weight_ignores_test_outcomes():
    cal = {"shared": np.array([-0.8, 0.4]), "own": np.array([1.0, 0.2])}
    test = {"shared": np.array([1.0]), "own": np.array([-1.0])}
    weight, pred = order.combine(cal, test)
    assert weight == 1 and pred.item() == 0
    assert order.combine(cal, cal)[0] == weight
    assert order.correct(pred).item() == 0.5


def test_roles_pick_closest_magnitudes_and_require_both_halves():
    g = np.ones((2, 2, 8, 2))
    g[..., 1] = [-0.3, -0.17, 0.13, 0.18, 0.6, 0.01, 0.02, 0]
    g[:, :, 7, 0] = 0
    g[1, 1, :2, 0] = 0
    keep, idx = sides.triples(g, 0.1)
    assert keep.tolist() == [True, False]
    assert idx[0].tolist() == [[1, 5, 3], [1, 5, 3]]


def test_reflected_path_can_reverse_the_local_order():
    # Both halves take the same three steps. Two arms are close to mirror symmetric.
    triple = mt.unit(np.array([[1.0, 0.1, 0], [0, 0, 1], [1.0, -0.1, 0]]))
    z = np.broadcast_to(triple, (3, 2, 3, 3))
    result = sides.measures(z)
    np.testing.assert_allclose(result["same"][:, 0], 1)
    np.testing.assert_allclose(result["crossed"][:, 0], 0)
    np.testing.assert_allclose(result["symmetric"][:, 0], 1)


def test_transfer_uses_disjoint_series_and_known_pan():
    z = mt.unit(np.random.default_rng(21).normal(size=(4, 2, 13, 6)))
    z[:, 1] = z[:, 0]

    def predict(m, d):
        return d[:, 0]

    rows = list(transfer.rows("fixture", z, predict))
    assert len(rows) == 36
    same = [r for r in rows if r["query_pan"] == r["reference_pan"]]
    assert all(r["own"] == r["same_half"] == 1 for r in same)
    z[:, 1] = z[:, 1, ::-1].copy()
    assert all(
        r["own"] == 0
        for r in transfer.rows("fixture", z, predict)
        if r["query_pan"] == r["reference_pan"]
    )
