"""Boundary ties, both-endpoint support and direction of decision changes."""

import numpy as np
import pytest

from face.studies.routing import cutoff, decision, support


def test_second_view_and_strict_boundary():
    q = np.eye(3)
    ref = np.array([[1, 2, 3], [9, -2, 3], [-1, 4, 0]])
    np.testing.assert_array_equal(support(q, ref), [1, 2, 3])
    x = np.arange(200, dtype=float)
    assert (x >= cutoff(x)).sum() == 2
    x[-2] = x[-3]
    assert (x >= cutoff(x)).sum() == 1
    assert not (x[:99] >= cutoff(x[:99])).any()
    with pytest.raises(ValueError):
        cutoff(np.array([np.nan]))


@pytest.mark.parametrize("routed", [True, False])
def test_decision_counts_each_error_transition_once(routed):
    labels = np.repeat(np.arange(4), 3)
    rng = np.random.default_rng(413)
    use = rng.random(len(labels)) < 0.5
    direct, gallery = rng.random((2, len(labels), len(labels))) < 0.5
    diff = labels[:, None] != labels
    same = ~diff & ~np.eye(len(labels), dtype=bool)
    row = decision(use, gallery, direct, same, diff, routed)
    for mask, group in ((diff, "impostor"), (same, "genuine")):
        pairs = list(zip(*np.nonzero(mask), strict=True))
        external = [(i, j) for i, j in pairs if not routed or (use[i] and use[j])]
        assert row[group] == len(pairs)
        assert row["using_gallery_" + group] == len(external)
        assert row["extra_" + group] == sum(gallery[p] and not direct[p] for p in external)
        assert row["lost_" + group] == sum(direct[p] and not gallery[p] for p in external)
        assert row["accepted_" + group] == sum(
            gallery[p] if p in external else direct[p] for p in pairs
        )
