"""Enumerate all matchings and rank budgets on small synthetic score orders."""

from itertools import combinations, combinations_with_replacement, permutations, product
from math import comb, factorial, prod
from random import Random

import pytest


def _candidate_limit(symmetric, p, k):
    """Minimum polynomial dimension sum over all colour capacities totalling k."""

    def dimension(t):
        if symmetric:
            return comb(2 * p + t - 1, 2)
        return p**2 + 2 * p * (t - 1) + comb(t - 1, 2)

    cost = [0]
    for total in range(1, k + 1):
        cost.append(min(dimension(t) + cost[total - t] for t in range(1, total + 1)))
    return cost[k]


def _required_ranks(order, p):
    """Minimum budget for each unlabelled matching, by direct comparisons."""
    out = {}
    for edges in combinations(order, p):
        used = frozenset.union(*edges)
        if len(used) != 2 * p:
            continue
        ranks = []
        for trial in edges:
            # Only the controls and the two endpoints of this trial compete.
            allowed = [e for e in order if e.isdisjoint(used - trial)]
            ranks.append(allowed.index(trial) + 1)
        out[edges] = max(ranks)
    return out


def _greedy(order, ranks):
    remaining = order
    selected = []
    for rank in ranks:
        edge = remaining[rank - 1]
        selected.append(edge)
        remaining = [e for e in remaining if e.isdisjoint(edge)]
    return tuple(selected)


@pytest.mark.parametrize("p", [2, 3])
@pytest.mark.parametrize("symmetric", [False, True])
@pytest.mark.parametrize("m", [1, 3])
def test_rank_envelopes(m, symmetric, p):
    # Each edge is unordered. In a rectangle the two vertex sets are disjoint.
    if symmetric:
        edges = combinations(range(m + 2 * p), 2)
        budget = comb(m + 2, 2)
        placements = comb(m + 2 * p, 2 * p)
        factor = factorial(2 * p) // (2**p * factorial(p))
        first = comb(2 * p, 2)
    else:
        n = m + 1
        edges = product(range(n + p), range(n + p, n + m + 2 * p))
        budget = (n + 1) * (m + 1)
        placements = comb(n + p, p) * comb(m + p, p)
        factor = factorial(p)
        first = p * p

    order = list(map(frozenset, edges))
    rng = Random(24533)
    for _ in range(5):
        rng.shuffle(order)
        required = _required_ranks(order, p)
        assert len(required) == placements * factor
        assert max(required.values()) == budget

        # Check the injection once for all k. Keys of required are in score order.
        constructed = set()
        for ranks in combinations_with_replacement(range(1, budget + 1), p):
            matching = _greedy(order, ranks)
            assert required[matching] <= ranks[-1]
            assert matching not in constructed
            constructed.add(matching)

        for k in range(1, budget + 1):
            winners = [match for match, r in required.items() if r <= k]
            candidates = {e for match in winners for e in match}
            limits = [_candidate_limit(symmetric, j, k) for j in range(1, p + 1)]
            assert len(candidates) <= limits[-1] <= k * first
            assert comb(k + p - 1, p) <= len(winners)
            assert len(winners) * factorial(p) <= prod(limits)
            assert prod(limits) <= k**p * factor * factorial(p)
            if symmetric and k >= 2:
                assert limits[1] == 5 * k


def _refill_ranks(scores, m, n, p):
    """Try each set of trial columns and each injection of distinct trial rows."""
    rows, cols = set(range(m + p)), set(range(n + p))
    for enrolled in combinations(cols, p):
        for probes in permutations(rows, p):
            ranks = []
            for row, col in zip(probes, enrolled, strict=True):
                trial = scores[row, col]
                if any(scores[i, col] >= trial for i in rows.difference(probes)):
                    break
                active = rows.difference(probes) | {row}
                ranks.append(
                    1
                    + sum(
                        max(scores[i, j] for i in active) >= trial
                        for j in cols.difference(enrolled)
                    )
                )
            else:
                yield max(ranks)


@pytest.mark.parametrize("p", [2, 3])
@pytest.mark.parametrize("m,n", [(1, 3), (3, 1), (2, 2)])
def test_refill_moments(m, n, p):
    rng = Random(9274)
    cells = list(product(range(m + p), range(n + p)))
    additive = {(i, j): (m + p) * j + i for i, j in cells}
    tight = list(_refill_ranks(additive, m, n, p))
    for _ in range(5):
        rng.shuffle(cells)
        for block in [1, 3]:
            scores = {cell: rank // block for rank, cell in enumerate(cells)}
            required = list(_refill_ranks(scores, m, n, p))
            for k in range(1, n + 2):
                upper = factorial(p) * comb(k + p - 1, p)
                winners = sum(r <= k for r in required)
                if block == 1:
                    assert winners >= comb(k + p - 1, p)
                assert winners <= upper
                assert sum(r <= k for r in tight) == upper
