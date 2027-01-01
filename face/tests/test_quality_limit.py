from itertools import combinations

import numpy as np
import pytest

from face.studies import quality_limit


def test_strata_against_enumerated_pairs_and_nonuniform_bootstrap():
    rng = np.random.default_rng(7)
    x = rng.standard_normal((33, 4, 10))
    x /= np.linalg.norm(x, axis=-1, keepdims=True)
    low = rng.random(x.shape[:2]) < 0.35
    w = np.vstack((np.ones(33, dtype=int), np.arange(33) % 3))
    cutoff = 0.21
    counts = quality_limit.strata(x, low, cutoff, w)
    expected = np.zeros((4, 3, len(w)), dtype=int)
    for i, j in combinations(range(x.size // 10), 2):
        a, b = divmod(i, 4)
        c, d = divmod(j, 4)
        k = int(low[a, b]) + int(low[c, d])
        mass = w[:, a] if a == c else w[:, a] * w[:, c]
        expected[int(a != c), k] += mass
        if x[a, b] @ x[c, d] > cutoff:
            expected[2 + int(a != c), k] += mass
    np.testing.assert_array_equal(np.stack(counts), expected)


def test_empty_stratum_fails():
    x = np.ones((5, 2, 1))
    with pytest.raises(ValueError, match="Empty"):
        quality_limit.strata(x, np.zeros((5, 2), bool), 1, np.ones((1, 5), int))


def test_muct_floor_and_operating_points_use_only_calibration_owners():
    from face.studies import camera_scores, quality_limit_muct, quality_mirror

    rng = np.random.default_rng(422)
    x, flip = rng.normal(size=(2, 24, 10, 12))
    train, test = camera_scores.split(np.arange(24))
    flip[test] = x[test] * 0.2 + flip[test]
    rows, summary = quality_limit_muct.assess(
        {42: (x, flip)}, {42: np.eye(12)[0]}, reps=10
    )
    _, r = quality_mirror.geometry(x, flip)
    assert len(rows) == 12
    for point in summary:
        matches = [row for row in rows if row["method"] == point["method"]]
        assert sum(s["genuine"] for s in matches) == 12 * 25
        assert sum(s["impostors"] for s in matches) == 12 * 11 * 25
        assert sum(s["tp"] for s in matches) / 300 == pytest.approx(point["tar"])
        assert sum(s["fa"] for s in matches) / 3300 == pytest.approx(point["fmr"])
        if point["method"] == "median":
            assert all(row["floor"] == np.median(r[train]) for row in matches)
