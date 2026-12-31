"""Pooled thresholds and joint resampling across all views of an identity."""

import weakref

import numpy as np
import pytest

from face.studies.axis_intervals import Tail, compare
from face.studies.local_intervals import compare as single_probe


def _stream(cube, far):
    table = Tail(cube.shape[1], probes=len(cube), far=far)
    for view in cube:
        table.add(view)
    return table


def _expanded(cal, test, far, *, repeats, seed):
    """Explicit roster duplication with no tail filtering or weighted counts."""
    rng = np.random.default_rng(seed)

    def sample(n):
        while True:
            ids = rng.integers(n, size=n)
            if np.unique(ids).size > 1:
                return ids

    def negatives(scores, ids):
        duplicate = scores[:, ids][:, :, ids]
        return duplicate[:, ids[:, None] != ids].ravel()

    def boundary(neg):
        return np.sort(neg)[::-1][int(far * neg.size)]

    differences = []
    for _ in range(repeats):
        c, t = sample(cal.shape[2]), sample(test.shape[2])
        rates = []
        for fit, evaluate in zip(cal, test, strict=True):
            threshold = boundary(negatives(fit, c))
            impostors = negatives(evaluate, t)
            genuine = evaluate[:, t, t]
            rates.append(
                np.array(
                    [
                        np.mean(genuine > boundary(impostors)),
                        np.mean(genuine > threshold),
                        np.mean(impostors > threshold),
                    ]
                )
            )
        differences.append(rates[1] - rates[0])
    low, high = np.percentile(differences, [2.5, 97.5], axis=0)
    return {
        "roc_low": low[0],
        "roc_high": high[0],
        "tar_low": low[1],
        "tar_high": high[1],
        "far_low": low[2],
        "far_high": high[2],
    }


@pytest.mark.parametrize("far", [0.0, 1e-4, 0.06, 0.35])
def test_matches_explicit_duplicate_rosters_for_all_views(far):
    rng = np.random.default_rng(78)
    cal = rng.integers(-10, 10, size=(2, 8, 6, 6))
    test = rng.integers(-14, 13, size=(2, 8, 9, 9))
    kwargs = {"repeats": 81, "seed": 183}
    expected = _expanded(cal, test, far, **kwargs)
    tables = [_stream(scores, far) for scores in (*cal, *test)]
    assert compare(*tables, **kwargs) == pytest.approx(expected)


def test_single_probe_matches_existing_bootstrap():
    rng = np.random.default_rng(917)
    scores = [rng.normal(size=(n, n)) for n in (16, 16, 24, 24)]
    tables = [_stream(x[None], 0.02) for x in scores]
    actual = compare(*tables, repeats=65)
    assert actual == pytest.approx(single_probe(*scores, far=0.02, repeats=65))


def test_pooled_cutoff_can_come_entirely_from_one_view_and_rejects_ties():
    n = 150
    scores = np.zeros((8, n, n))
    scores[5] = np.arange(n * n).reshape(n, n) // 13
    for k, matrix in enumerate(scores):
        np.fill_diagonal(matrix, 10000 + k)
    tail = _stream(scores, far=0.002)
    neg = scores[:, ~np.eye(n, dtype=bool)].ravel()
    cutoff = np.sort(neg)[::-1][int(0.002 * neg.size)]
    assert tail.cut() == cutoff
    assert tail.far_at(cutoff) == np.mean(neg > cutoff)
    assert tail.far_at(cutoff + 1) == np.mean(neg > cutoff + 1)
    np.testing.assert_array_equal(tail.genuine, scores.diagonal(axis1=1, axis2=2))
    with pytest.raises(ValueError, match="Insufficient impostor tail"):
        tail.far_at(-1)


def test_omitted_high_scoring_identity_can_exhaust_the_cached_tail():
    # The first 4,096 high scores all involve the same identity. A draw
    # omitting it cannot identify the next cutoff from the retained prefix.
    n = 300
    view = np.zeros((n, n))
    view[0, :] = view[:, 0] = 1
    table = Tail(n)
    for _ in range(8):
        table.add(view)
    assert table.cut() == 1 and table.far_at(1.0) == 0
    with pytest.raises(ValueError, match="Insufficient impostor tail for resampled"):
        compare(table, table, table, table, repeats=20)


def test_transfer_outside_cached_support_fails_instead_of_undercounting():
    cal = _stream(np.zeros((1, 100, 100)), 1e-4)
    test = _stream(np.ones((1, 100, 100)), 1e-4)
    with pytest.raises(ValueError, match="Insufficient impostor tail for transferred"):
        compare(cal, cal, test, test, repeats=1)


def test_stream_does_not_retain_or_mutate_input():
    table = Tail(8, probes=1)
    scores = np.eye(8)
    ref = weakref.ref(scores)
    table.add(scores)
    np.testing.assert_array_equal(scores, np.eye(8))
    scores.fill(-1)
    del scores
    assert ref() is None
    np.testing.assert_array_equal(table.genuine, np.ones((1, 8)))
    assert table.cut() == 0


def test_incomplete_or_incompatible_rosters_cannot_be_used():
    table = Tail(3, probes=1)
    with pytest.raises(ValueError, match="Missing"):
        table.cut()
    with pytest.raises(ValueError, match="finite"):
        table.add(np.full((3, 3), np.nan))
    table.add(np.eye(3))
    with pytest.raises(ValueError, match="Too many"):
        table.add(np.eye(3))
    other = _stream(np.eye(3)[None], 0.1)
    with pytest.raises(ValueError, match="FAR"):
        compare(table, other, table, table)
    with pytest.raises(ValueError, match="Mismatched"):
        compare(table, _stream(np.eye(4)[None], 1e-4), table, table)
