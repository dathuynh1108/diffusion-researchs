"""Synthetic checks for gallery jackknife scoring and fixed-budget selection."""

import numpy as np
import pytest

from face.studies import distance_stability as study
from face.studies.connectivity import _centroid_cosine, edges
from face.studies.diffusion_distance import full_scores


def test_reduced_rows_match_full_state_diffusion():
    rng = np.random.default_rng(118)
    z = rng.normal(size=(110, 30))
    z /= np.linalg.norm(z, axis=1, keepdims=True)
    query, ref = z[:50], z[50:]
    triples = np.array([[0, 1, 2], [0, 40, 20], [33, 48, 10], [49, 41, 23]])
    w, g, _ = edges(query, ref)
    expected = full_scores(w, g)
    expected.update(cosine=query @ query.T, centroid=_centroid_cosine(w, ref))
    actual = study.pair_scores(query, ref, triples)
    assert set(actual) == {"sym_a0", "centroid", "cosine", "dd2_a0", "dd2_a1"}
    for key, values in actual.items():
        dense = expected[key][triples[:, :1], triples[:, 1:]]
        np.testing.assert_allclose(values, dense, atol=1e-12, rtol=1e-12)


def test_identical_endpoint_draw_and_complementary_gallery_membership():
    q = np.random.default_rng(0).normal(size=(960, 24))
    q /= np.linalg.norm(q, axis=1, keepdims=True)
    sample = study.sample_triples(q, np.random.default_rng(50))
    np.testing.assert_array_equal(sample, study.sample_triples(q, np.random.default_rng(50)))
    a, p, n = sample.T
    assert len(a) == len(set(a // 12))
    assert (a != p).all() and (a // 12 == p // 12).all() and (a // 12 != n // 12).all()
    assert (abs(((q[p] - q[n]) * q[a]).sum(1)) < 0.005).all()
    g = study.galleries()
    np.testing.assert_array_equal(g["half"], np.r_[0:40, 120:160])
    assert sorted([*g["half"], *g["complement"]]) == list(range(160))


def test_remove_every_reference_exactly_once(monkeypatch):
    seen = []

    def score(q, ref, triples):
        seen.append(ref.ravel())
        return {"test": np.array([[1.0, 0.0]])}

    monkeypatch.setattr(study, "pair_scores", score)
    rows = np.arange(32)
    out = study.jackknife(np.zeros((3, 1)), rows.reshape(4, 8, 1), [[0, 1, 2]])
    np.testing.assert_array_equal(out["test"], np.ones((5, 1)))
    np.testing.assert_array_equal(seen[0], rows)
    for block, kept in enumerate(seen[1:]):
        np.testing.assert_array_equal(kept, rows[rows % 8 // 2 != block])


def test_candidate_sign_cannot_affect_retention_or_budget():
    margins = np.tile([1.0, -1.0, 0.0, 4.0, -4.0], (5, 1))
    margins[1, 3] = -1
    margins[2, 4] = 0
    stable, top = study.selectors(margins)
    assert stable.tolist() == [True, True, False, False, False]
    assert top.tolist() == [False, False, False, True, True]
    flipped = margins * [1, -1, 1, -1, 1]
    np.testing.assert_array_equal(study.selectors(flipped), (stable, top))
    row = study.counts(margins[0], stable, top)
    assert row["loss"] == 2.5 and row["ties"] == 1
    assert row["margin"] == row["stable"] == 2 and row["stable_loss"] == 1
    assert row["overlap"] == 0
    margins[0, 0] = np.nan
    with pytest.raises(ValueError, match="Invalid"):
        study.selectors(margins)


def test_aggregate_repeated_strata_and_empty_retained_sets():
    rejected = study.counts(np.array([-1.0]), np.array([False]), np.array([True]))
    retained = study.counts(np.array([1.0]), np.array([True]), np.array([True]))
    summary, panels = study.aggregate(
        [
            (1, "mixed_both", "method", rejected),
            (1, "mixed_both", "method", retained),
            (2, "mixed_neither", "method", rejected),
        ]
    )
    assert len(panels) == 2
    assert summary[0]["retention"] == 0.5 and summary[0]["margin_error"] == 0.5
    assert summary[0]["stable_error"] == 0 and summary[0]["unstable_error"] == 1
    assert summary[1]["stable_error"] is None
    with pytest.raises(ValueError, match="Unequal"):
        study.aggregate([(1, "half", "method", rejected)])
