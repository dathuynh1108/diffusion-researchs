"""Small score-shift controls, including ties at the allowed impostor budget."""

import numpy as np
import pytest

from face.studies.positive_shift import summarize


def test_uniform_shift_only_changes_fixed_cutoff_rates():
    g = np.array([0.25, 0.375, 0.50, 0.75])
    i = np.array([0.125, 0.25, 0.375, 0.375, 0.625])
    within = np.array([True, False, True, False])
    a = summarize(g, i, within, 0.5, 0.5, 1)
    b = summarize(g + 0.125, i + 0.125, within, 0.5, 0.625, 1)
    assert a["impostor_boundary"] == 0.375
    assert b["impostor_boundary"] == 0.5
    assert b["at_a0_tar"] > a["at_a0_tar"]
    assert b["at_a0_far"] > a["at_a0_far"]
    assert b["recalibration_change"] == -1
    for k in (
        "p10_minus_boundary",
        "calibrated_true_accepts",
        "calibrated_false_accepts",
        "at_equal_budget_tar",
    ):
        assert b[k] == pytest.approx(a[k])
