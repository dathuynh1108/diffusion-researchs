"""Independent dense walks and invariants for the single-identity replacement audit."""

import numpy as np
import pytest
import torch

from face.studies.support_swap import (
    STATES,
    conditions,
    count_effects,
    score,
    table,
    triples_by_anchor,
)


def unit_rows(x):
    return x / np.linalg.norm(x, axis=1, keepdims=True)


def dense_scores(q, refs, triple, k):
    """Physically remove dropped references and compute every endpoint score."""

    def knn(x):
        w = np.zeros_like(x)
        for i, row in enumerate(x):
            selected = np.argsort(-row)[:k]
            w[i, selected] = np.exp(row[selected] / 0.07)
        return w

    sims = q @ refs.T
    w = knn(sims)
    graph = refs @ refs.T
    np.fill_diagonal(graph, -np.inf)
    g = knn(graph)
    g = np.maximum(g, g.T)
    n = len(q)
    adj = np.block([[np.zeros((n, n)), w], [w.T, g]])
    degrees = adj.sum(1)
    transition = adj / degrees[:, None]
    # Every interior node must be a reference. Never propagate from a query
    # after the initial transition, including unscored bystanders.
    restricted = transition.copy()
    restricted[:n] = 0
    third = transition @ restricted @ restricted
    fourth = third @ restricted
    static = restricted.copy()
    static[n:] = adj[n:] / g.sum(1)[:, None]
    static_third = transition @ static @ static
    a, *targets = triple
    direct = q[targets] @ q[a]
    density = np.sort(sims, axis=1)[:, -k:].mean(1)
    center = unit_rows(w @ refs)
    return {
        "cosine": direct,
        "candidate_density": -density[targets],
        "local_scaling": 2 * direct - density[a] - density[targets],
        "centroid": center[targets] @ center[a],
        "h3": third[a, targets],
        "h3_sym": third[a, targets] * np.sqrt(degrees[a] / degrees[targets]),
        "h3_flat": third[a, targets] / degrees[targets],
        "static_h3": static_third[a, targets],
        "static_flat": static_third[a, targets] / degrees[targets],
        "h4_unit": np.sqrt(
            (fourth[a, targets] * fourth[targets, a]) / (fourth[a, a] * fourth[targets, targets])
        ),
    }


def fixture():
    rng = np.random.default_rng(92)
    q = unit_rows(rng.normal(size=(8, 11)))
    r = unit_rows(rng.normal(size=(16, 11)))
    triples = np.array([[6, 3, 7], [1, 4, 0], [6, 3, 7]])
    keep = np.ones((3, 16), bool)
    keep[0, [2, 3, 12, 13]] = False
    keep[1, [0, 1, 14, 15]] = False
    keep[2, [2, 3, 14, 15]] = False
    return q, r, triples, keep


def batched(q, r, triples, keep):
    q, r = torch.from_numpy(q), torch.from_numpy(r)
    result = score(q, r, table(q, r), torch.from_numpy(triples), torch.from_numpy(keep), k=4)
    return {name: value.numpy() for name, value in result.items()}


def test_batched_scores_match_full_numpy_after_removing_donors():
    q, r, triples, keep = fixture()
    got = batched(q, r, triples, keep)
    for i, (triple, mask) in enumerate(zip(triples, keep, strict=True)):
        expected = dense_scores(q, r[mask], triple, 4)
        assert got.keys() == expected.keys()
        for name, value in expected.items():
            np.testing.assert_allclose(got[name][i], value, rtol=1e-11, atol=1e-14, err_msg=name)


def test_bystanders_change_full_reference_degrees_but_leave_static_scores_unchanged():
    q, r, triples, keep = fixture()
    all_queries = batched(q, r, triples[:1], keep[:1])
    alone = batched(q[triples[0]], r, np.array([[0, 1, 2]]), keep[:1])
    for key in ("cosine", "centroid", "candidate_density", "static_h3", "static_flat"):
        np.testing.assert_allclose(all_queries[key], alone[key], rtol=1e-12)
    for key in ("h3", "h3_flat"):
        assert np.all(all_queries[key] < alone[key])


def test_ambiguous_neighbor_at_active_cutoff_raises():
    q, r, triples, keep = fixture()
    q = np.pad(q, ((0, 0), (0, 1)))
    r = np.pad(r, ((0, 0), (0, 1)))
    q[triples[0, 0]] = np.eye(q.shape[1])[-1]
    with pytest.raises(ValueError, match="tie"):
        batched(q, r, triples, keep)


def test_removed_reference_with_tied_neighbors_cannot_block_the_remaining_graph():
    q, r, triples, keep = fixture()
    expected = batched(q, r, triples[:1], keep[:1])
    q = np.pad(q, ((0, 0), (0, 1)))
    r = np.pad(r, ((0, 0), (0, 1)))
    # An orthogonal donor has zero similarity to every retained reference.
    r[np.flatnonzero(~keep[0])[0]] = np.eye(r.shape[1])[-1]
    actual = batched(q, r, triples[:1], keep[:1])
    for key in expected:
        np.testing.assert_allclose(actual[key], expected[key], rtol=1e-12, atol=1e-14)


def test_eight_swaps_hold_all_78_bystanders_fixed():
    i, j = 12, 59
    a, b, c, m = 95, 89, 91, 83
    masks = conditions(i, j, (a, b, c, m)).reshape(8, 100, 8)
    assert np.all(masks == masks[:, :, :1])
    expected = {
        "absent": {a, b},
        "impostor": {a, j},
        "sham_absent": {a, c},
        "matched_absent": {a, m},
        "genuine": {i, b},
        "both": {i, j},
        "sham_genuine": {i, c},
        "matched_genuine": {i, m},
    }
    background = set(range(80)) - {i, j}
    assert len(STATES) == len(expected)
    for name, mask in zip(STATES, masks, strict=True):
        assert set(np.flatnonzero(mask[:, 0])) == background | expected[name]
    with pytest.raises(ValueError):
        conditions(i, i, (a, b, c, m))
    with pytest.raises(ValueError):
        conditions(i, j, (a, b, c, c))


def test_one_draw_per_eligible_identity_and_targeted_sham_excludes_other_donors():
    rng = np.random.default_rng(301)
    q = unit_rows(rng.normal(size=(960, 12)))
    # All views of person zero are identical. No other image lies near cosine one.
    q[:12] = q[0]
    refs = unit_rows(rng.normal(size=(800, 12)))
    draws = triples_by_anchor(q, refs, rng)
    assert [int(triple[0]) // 12 for triple, *_ in draws] == list(range(1, 80))
    for (a, p, n), masks, best_gap, random_gap in draws:
        assert a != p and a // 12 == p // 12 and n // 12 != a // 12
        assert abs(q[a] @ q[p] - q[a] @ q[n]) < 0.005
        assert masks.shape == (8, 800) and np.all(masks.sum(1) == 640)
        slots = masks[:, 80 * 8 :: 8]
        excluded = np.flatnonzero(slots[:3].any(0))
        assert len(excluded) == 3
        profile = (refs @ q[a]).reshape(100, 8).max(1)
        gap = np.abs(profile[80:] - profile[n // 12])
        assert random_gap == pytest.approx(gap[np.flatnonzero(slots[6])[0]])
        gap[excluded] = np.inf
        assert best_gap == pytest.approx(gap.min())
        assert np.flatnonzero(slots[7]).tolist() == [int(gap.argmin())]


def test_sham_minus_real_sign_and_strict_flips_exclude_ties():
    values = np.array(
        [
            [1, -1, 1, -1, -1, 1, -1, 1],
            [-1, 0, 1, -1, 1, 1, 0, 1],
        ]
    )
    got = count_effects(values)
    assert got["impostor"] == 0.25
    assert got["absent_real_lost"] == 1 and got["absent_real_fixed"] == 0
    assert got["absent_sham_fixed"] == got["absent_matched_lost"] == 1
    assert got["genuine_real_fixed"] == 1 and got["genuine_sham_lost"] == 0
    assert got["absent_excess_loss"] == 0.75
    assert got["absent_matched_loss"] == -0.25
    assert got["genuine_excess_loss"] == -0.75
    assert got["genuine_matched_loss"] == 0
