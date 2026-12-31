"""Repeat draws must preserve enrollment sets and pair on draw ID."""

import numpy as np
import pytest

from face.studies.pose_repeat import sample, sensitivity


def test_sample_is_local_and_reproducible():
    f, p = np.arange(8), np.arange(8, 12)
    groups = [[(f, p)]]
    first = sample(groups, 123)
    again = sample(groups, 123)
    for i, original in enumerate((f, p)):
        np.testing.assert_array_equal(first[0][0][i], again[0][0][i])
        np.testing.assert_array_equal(np.sort(first[0][0][i]), original)
        assert not np.shares_memory(first[0][0][i], original)


def test_draw_alignment_uses_frontal_then_same_roster_baselines():
    def row(roster, method, draw, value):
        data = {"probe": "profile", "roster": roster, "method": method, "draw": draw}
        return {**data, **dict.fromkeys(("rank1", "tar", "far", "frozen_tar", "frozen_far"), value)}

    rows = [
        row("FFFF", "mean", 1, 0.1),
        row("FFFF", "mean", 2, 0.3),
        row("FFPP", "mean", 2, 0.7),
        row("FFPP", "mean", 1, 0.2),
        row("FFPP", "arc", 1, 0.4),
        row("FFPP", "arc", 2, 0.8),
    ]
    _, mean, arc = sensitivity(rows)
    assert mean["rank1_delta"] == pytest.approx(0.25)
    assert arc["baseline"] == "FFPP_mean" and arc["rank1_wins"] == 2
    assert arc["rank1_min"] == pytest.approx(0.1)
    with pytest.raises(ValueError, match="Missing draws"):
        list(sensitivity(rows[:-1]))
