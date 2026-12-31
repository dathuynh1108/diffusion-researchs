"""Synthetic CPU tests for the common-endpoint CFP graph control."""

from itertools import product

import numpy as np
import pytest

from face.studies.distance_study import scores
from face.studies.pose_graph import METHODS, PROBES, ROSTERS, matrices


def _cohort():
    rng = np.random.default_rng(3402)
    # Unequal fold sizes expose accidental use of the previous fold's offsets.
    ids = iter(rng.permutation(85 * 9).reshape(85, 9))
    groups = []
    for i in range(10):
        views = [next(ids) for _ in range(8 + i % 2)]
        groups.append([(v[:6], v[6:]) for v in views])
    z = rng.normal(size=(85 * 9, 512))
    return z / np.linalg.norm(z, axis=1, keepdims=True), groups


def test_scores_match_full_e5_on_both_poses_and_rosters():
    z, groups = _cohort()
    results = matrices(z, groups)
    assert len(results) == 10
    for fold, block in zip(groups, results, strict=True):
        assert set(block) == set(product(PROBES, ROSTERS, METHODS))
        n = len(fold)
        ends = [f[0] for f, _ in fold] + [p[0] for _, p in fold] + [f[5] for f, _ in fold]
        for roster in ("FFFF", "FFPP"):
            refs = []
            for f, p in fold:
                refs.extend(
                    [f[1], f[2], f[3], f[4]] if roster == "FFFF" else [f[1], f[2], p[1], p[2]]
                )
            assert not set(refs).intersection(ends)
            expected = scores(z[ends], z[refs], k=30)
            for i, probe in enumerate(("front", "profile")):
                for method in ("cosine", "centroid", "h2_sym", "sym_a0", "dd2_a0"):
                    actual = block[probe, roster, method]
                    assert actual.shape == (n, n)
                    assert actual.dtype == np.float64 and np.isfinite(actual).all()
                    np.testing.assert_allclose(
                        actual, expected[method][i * n : i * n + n, -n:], rtol=1e-12, atol=1e-12
                    )


def test_profile_support_change_leaves_frontal_roster_and_direct_scores_fixed():
    z, groups = _cohort()
    first = matrices(z, groups)[0]
    for _, p in groups[0]:
        z[p[1:3]] *= -1
    second = matrices(z, groups)[0]
    for probe, roster, method in first:
        key = probe, roster, method
        if roster == "FFFF" or method == "cosine":
            np.testing.assert_array_equal(first[key], second[key])
        else:
            assert not np.allclose(first[key], second[key])


def test_rejects_image_reuse_or_too_few_references():
    z, groups = _cohort()
    with pytest.raises(ValueError, match="references"):
        matrices(z, [groups[0][:7], *groups[1:]])
    groups[0][0][1][2] = groups[0][0][0][5]
    with pytest.raises(ValueError, match="Repeated"):
        matrices(z, groups)
