"""Regression checks for cosine selection, path exclusion and panel inference."""

import numpy as np
import pytest

from face.studies.connectivity import (
    CONTROLS,
    edges,
    evaluate,
    kernels,
    matched,
    reference_scores,
    rewire,
)
from face.studies.connectivity_eval import GALLERIES, PANELS, summarize
from face.studies.connectivity_swap import crossover, rotate, strata


@pytest.mark.parametrize(("negative", "expected"), [(0.417, 1.0), (0.423, 0.0), (0.420, 0.5)])
def test_near_cosines_have_no_automatic_chance_level(negative, expected):
    labels = np.repeat([0, 1], 2)
    s = np.where(labels[:, None] == labels, 0.42, negative)
    np.fill_diagonal(s, 1)
    sets = matched(s, labels)
    assert "bracket" not in sets
    assert sets["all"].shape == (3, 8)
    assert sets["nearest"].shape == (3, 4)
    coverage, [row] = evaluate({"cosine": s}, sets["nearest"])
    assert row["accuracy"] == expected
    assert coverage["direct_ties"] == (4 if expected == 0.5 else 0)


def test_bracket_uses_both_strict_sides_and_preserves_errors():
    labels = np.repeat([0, 1, 2], 2)
    s = np.eye(6)
    s[0] = [1, 0.42, 0.42, 0.4198, 0.4201, 0.4203]
    triples = matched(s, labels)
    np.testing.assert_array_equal(triples["nearest"][:, 0], [0, 1, 2])
    a, _p, n = triples["bracket"]
    assert set(n[a == 0]) == {3, 4}
    m = s.copy()
    m[0, 3], m[0, 4] = 0.9, 0.1
    counts, [base, other] = evaluate({"cosine": s, "method": m}, triples["bracket"])
    assert counts["direct_ties"] == 0 and base["accuracy"] == 0.5
    assert other["lost"] == other["corrected"] == 1
    assert other["correction"] == 1 and other["preservation"] == 0


def test_triples_exclude_self_and_never_rebalance_nearest():
    rng = np.random.default_rng(5)
    labels = np.repeat(np.arange(6), 4)
    s = rng.normal(0.4, 0.003, (24, 24))
    s = (s + s.T) / 2
    sets = matched(s, labels)
    for key, (a, p, n) in sets.items():
        assert np.all(a != p)
        assert np.all(labels[a] == labels[p]) and np.all(labels[a] != labels[n])
        assert np.all(np.abs(s[a, p] - s[a, n]) < (0.001 if "tight" in key else 0.005))
    expected = []
    for i, j in zip(*np.where(labels[:, None] == labels), strict=True):
        neg = np.where(labels != labels[i])[0]
        best = neg[np.abs(s[i, neg] - s[i, j]).argmin()]
        if i != j and abs(s[i, j] - s[i, best]) < 0.005:
            expected.append([i, j, best])
    np.testing.assert_array_equal(sets["nearest"].T, expected)


def synthetic():
    rng = np.random.default_rng(135)
    z = rng.standard_normal((32, 8))
    z /= np.linalg.norm(z, axis=1, keepdims=True)
    return z[:8], z[8:]


def test_killed_walk_excludes_the_direct_edge_and_all_query_intermediates():
    q, r = synthetic()
    scores, _ = reference_scores(q, r, 32, k=5)
    w, g, _ = edges(q, r, k=5)
    qr, rr, rq = kernels(w, g)
    np.testing.assert_allclose(qr.sum(1), 1)
    np.testing.assert_allclose(rr.sum(1) + rq.sum(1), 1)
    n = len(q)
    matrix = np.block([[np.zeros((n, n)), w], [w.T, g]])
    matrix /= matrix.sum(1, keepdims=True)
    walk = matrix.copy()
    for t in (2, 3, 4):
        walk[:, :n] = 0
        walk = walk @ matrix
        np.testing.assert_allclose(scores[f"h{t}"], walk[:n, :n])
    assert not np.allclose(scores["h4"], np.linalg.matrix_power(matrix, 4)[:n, :n])
    assert np.all(scores["common"].diagonal() == 5)
    np.testing.assert_allclose(scores["jaccard"].diagonal(), 1)
    np.testing.assert_allclose(scores["weighted_centroid"].diagonal(), 1)


def test_graph_permutation_equivariance_and_weighted_centroid_identity():
    q, r = synthetic()
    scores, _ = reference_scores(q, r, 51, k=5)
    shuffled, _ = reference_scores(q[::-1], r[::-1], 51, k=5)
    for key in set(scores) - {"rewired_h3"}:
        np.testing.assert_allclose(scores[key], shuffled[key][::-1, ::-1], atol=1e-12)
    links, _, _ = edges(q, r, 5)
    kernel = links @ (r @ r.T) @ links.T
    diag = np.sqrt(kernel.diagonal())
    np.testing.assert_allclose(
        scores["weighted_centroid"], kernel / np.outer(diag, diag), atol=1e-12
    )


def test_reference_scramble_preserves_degree_and_weight_multiset():
    q, r = synthetic()
    _, g, _ = edges(q, r, k=5)
    h, stats = rewire(g, 5)
    assert stats["attempts"] == 10 * stats["edges"] and stats["accepted"] > 0
    assert not np.array_equal(g, h) and not h.diagonal().any()
    np.testing.assert_array_equal(h, h.T)
    np.testing.assert_array_equal(np.sort(h.ravel()), np.sort(g.ravel()))
    np.testing.assert_array_equal((h > 0).sum(1), (g > 0).sum(1))
    np.testing.assert_array_equal(rewire(g, 5)[0], h)


def test_paired_panels_instead_of_independent_triples():
    rows = []
    for panel in range(1, PANELS + 1):
        for name in GALLERIES:
            for key in (*CONTROLS, "h3"):
                n = panel * 100
                rate = panel / 100 + 0.1 * (key == "h3")
                rows.append(
                    {
                        "panel": panel,
                        "gallery": name,
                        "set": "nearest",
                        "method": key,
                        "accuracy": rate,
                        "triples": n,
                        "wins": round(rate * n),
                        "ties": 0,
                        "corrected": 0,
                        "lost": 0,
                        "correction": rate,
                        "preservation": rate,
                    }
                )
    summary, contrasts = summarize(rows)
    assert summary[0]["accuracy"] != summary[0]["pooled"]
    assert len(contrasts) == 2 * len(CONTROLS)
    for entry in contrasts:
        assert entry["simultaneous_low"] == pytest.approx(0.1)
        assert entry["simultaneous_high"] == pytest.approx(0.1)
    with pytest.raises(ValueError, match="Lost panel"):
        summarize(rows[:-1])


def test_posthoc_swap_keeps_partition_and_coverage_strata():
    panels = np.arange(2000).reshape(25, 80)
    donors = rotate(panels)
    assert set(donors[:12].flat) == set(panels[:12].flat)
    assert set(donors[12:].flat) == set(panels[12:].flat)
    for left, right in zip(panels, donors, strict=True):
        assert not np.intersect1d(left, right).size
    presence = np.repeat([True, False], 3)
    triples = np.array([[0, 0, 3, 3], [1, 1, 4, 4], [2, 5, 2, 5]])
    groups = strata(triples, presence)
    assert len(groups) == 4 and all(chunk.shape == (3, 1) for chunk in groups.values())
    np.testing.assert_array_equal(groups["impostor_only"].ravel(), [3, 4, 2])
    np.testing.assert_array_equal(groups["genuine_only"].ravel(), [0, 1, 5])
    with pytest.raises(ValueError, match="inconsistent"):
        strata(triples[[0, 2, 1]], presence)


def test_crossover_reorients_both_sides_and_counts_ties():
    covered = np.array([True, True, False, False])
    triples = np.array([[0, 2], [1, 3], [2, 0]])
    first = np.zeros((4, 4))
    first[0, 1] = first[2, 0] = 1
    other = -first
    scores = {"constant": first, "coverage": first, "ties": first}
    reversed_scores = {"constant": first, "coverage": other, "ties": first * 0}
    stable, flips, ties = crossover(triples, covered, scores, reversed_scores)
    assert stable["always_right"] == stable["always_wrong"] == 1
    assert stable["genuine_only"] == stable["impostor_only"] == 0.5
    assert flips["genuine_only"] == 1 and flips["impostor_only"] == 0
    assert flips["follows_coverage"] == 2
    assert ties["any_ties"] == 2 and ties["follows_coverage"] == 0
