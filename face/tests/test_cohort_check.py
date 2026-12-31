import numpy as np
import pytest

from face.studies.cohort_check import symmetric


def test_symmetric_uses_each_endpoints_own_population_statistics():
    direct = np.array([[1, 0.5], [0.5, 1]])
    references = np.array([[0, 0.25, 0.75], [-1, 0.5, 1]])
    score = symmetric(direct, references)
    expected = np.mean([(0.5 - r.mean()) / r.std(ddof=0) for r in references])
    assert score[0, 1] == pytest.approx(expected)
    np.testing.assert_array_equal(score, score.T)
    adaptive = symmetric(direct, references, 2)
    # First endpoint z=0, second endpoint z=-1 on their respective top two.
    assert adaptive[0, 1] == pytest.approx(-0.5)
    np.testing.assert_allclose(adaptive, symmetric(direct, references[:, ::-1], 2))


def test_near_cosine_gap_does_not_imply_equal_odds():
    direct = np.eye(3)
    direct[0, 1] = direct[1, 0] = 0.420
    direct[0, 2] = direct[2, 0] = 0.417
    reference = np.array([[0.1, 0.3], [0.4, 0.6], [0.1, 0.3]])
    normalized = symmetric(direct, reference)
    assert direct[0, 1] > direct[0, 2]
    assert normalized[0, 1] < normalized[0, 2]


def test_reject_undefined_adaptive_scores():
    cohort = np.array([[1, 0, 1], [0, 0, 1]])
    with pytest.raises(ValueError, match="standard deviation"):
        symmetric(np.eye(2), cohort, 2)
    with pytest.raises(ValueError, match="cohort size"):
        symmetric(np.eye(2), cohort, 4)
    with pytest.raises(ValueError, match="row"):
        symmetric(np.eye(3), cohort)
