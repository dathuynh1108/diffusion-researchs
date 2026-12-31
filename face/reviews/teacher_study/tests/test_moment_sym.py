"""Exact synthetic checks of the symmetric, strict rank-one moment bound."""

from collections import Counter
from itertools import combinations, permutations
from math import factorial, perm

import pytest
from face.reviews.teacher_study.analysis.moments import moment


def _two_trial_placements(edges):
    # Given one trial edge, the other must be the top edge on its complement.
    # A mutual choice counts once per first edge, with four possible orientations.
    best = {e: next(f for f in edges if e.isdisjoint(f)) for e in edges}
    return 4 * sum(best[best[e]] == e for e in edges)


@pytest.mark.parametrize("m", range(1, 5))
def test_exact_two_trial_envelope(m):
    # Fix the global maximum uv and relabel W by decreasing score to u.
    # Moving both stars above W-W preserves every successful split of uv.
    # The number of successful placements pairing u with v remains eight.
    r = m + 2
    u, v = r, r + 1
    outside = range(r)
    prefix = [(u, v)] + [(u, w) for w in outside]
    suffix = list(combinations(outside, 2))
    counts = Counter()
    for order in permutations(outside):
        ranked = prefix + [(v, w) for w in order] + suffix
        count = _two_trial_placements([frozenset(e) for e in ranked])
        counts[count] += 1

    tight = factorial(r - 1) + factorial(r - 2)
    assert counts == {16: factorial(r) - tight, 24: tight}
    assert max(counts) / perm(m + 4, 4) == moment(m, 2)


@pytest.mark.parametrize("m,p", [(1, 1), (4, 1), (1, 2), (4, 2), (1, 3), (2, 3)])
def test_additive_scores_attain_bound(m, p):
    # Distinct binary weights guarantee distinct sums on unordered edges.
    vertices = {1 << i for i in range(m + 2 * p)}
    count = 0
    for slots in permutations(vertices, 2 * p):
        controls = vertices.difference(slots)
        trials = zip(slots[::2], slots[1::2], strict=True)
        if all(
            a + b == max(x + y for x, y in combinations(controls | {a, b}, 2))
            for a, b in trials
        ):
            count += 1

    assert count == factorial(2 * p)
    assert count / perm(m + 2 * p, 2 * p) == moment(m, p)
