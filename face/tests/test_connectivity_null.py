import numpy as np
import pytest

from face.studies.connectivity_null import panel, scores


def test_pure_noise_has_distinct_views_and_fixed_crossover_donors():
    query, (covered, external, a, b), labels = panel(10, 0, people=8)
    assert len(np.unique(np.vstack((query, covered, external)), axis=0)) == 96 + 64 + 64
    np.testing.assert_array_equal(covered, np.vstack((a[:32], b[:32])))
    np.testing.assert_array_equal(a[32:], b[32:])
    np.testing.assert_array_equal(a[32:], external[:32])
    np.testing.assert_array_equal(np.bincount(labels), [12] * 8)
    np.testing.assert_allclose(np.linalg.norm(query, axis=1), 1)
    with pytest.raises(ValueError):
        panel(10, -0.1)


def test_perfect_correlation_shares_only_the_identity_prototype():
    query, (covered, external, _, _), labels = panel(11, 1, people=8)
    np.testing.assert_allclose(query, covered[8 * labels])
    assert len(np.unique(np.vstack((query, external)), axis=0)) == 16


def test_reverse_score_removes_candidate_degree_up_to_anchor_rescaling():
    query, galleries, _ = panel(12, 0.45, people=8)
    result = scores(query, galleries[2], 51)
    degree = result["degree"][0]
    np.testing.assert_allclose(
        result["reverse_h3"], result["h3"] * degree[:, None] / degree[None, :]
    )
