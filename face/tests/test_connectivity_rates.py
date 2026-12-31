import json
from math import inf, nextafter

import numpy as np
import pytest

from face.studies.connectivity_rates import METHODS, RateCheck


def test_unfiltered_rates_match_exhaustive_directed_pairs():
    rng = np.random.default_rng(2037)
    labels = np.repeat(np.arange(10), 4)
    different = labels[:, None] != labels[None, :]
    genuine = ~different & ~np.eye(len(labels), dtype=bool)
    check = RateCheck()
    panels = []
    for panel in range(25):
        # Concentrate the top of the calibration tail in the first panel.
        matrix = rng.random(different.shape) + (panel == 0)
        np.fill_diagonal(matrix, -np.inf)
        check.add(panel, {key: matrix + i for i, key in enumerate(METHODS)}, labels)
        panels.append(matrix)
    calibration = np.array(panels[:12])[:, different].ravel()
    impostor = np.array(panels[12:])[:, different].ravel()
    positives = np.array(panels[12:])[:, genuine].ravel()
    budget = len(calibration) // 1000
    boundary = np.sort(calibration)[-budget - 1]
    rows = check.results()
    assert [row["method"] for row in rows] == list(METHODS)
    for i, row in enumerate(rows):
        assert row["threshold"] == nextafter(boundary + i, inf)
        assert row["calibration_false_accepts"] == budget
        assert row["calibration_impostor_ties"] == 1
        assert row["impostor_pairs"] == len(impostor)
        assert row["genuine_pairs"] == len(positives)
        assert row["far"] == (impostor > boundary).mean()
        assert row["tar"] == (positives > boundary).mean()
    json.dumps(rows, allow_nan=False)


def test_reject_boundary_ties_without_recalibrating_or_dropping_zero_scores():
    labels = np.repeat(np.arange(6), 2)
    check = RateCheck()
    for panel in range(25):
        matrix = np.zeros((12, 12))
        if panel >= 12:
            matrix[0, 1] = 1
            matrix[0, 2] = 1
        check.add(panel, {key: matrix for key in METHODS}, labels)
    row = check.results()[0]
    assert row["calibration_budget"] == 1
    assert row["calibration_false_accepts"] == row["calibration_far"] == 0
    assert row["calibration_impostor_ties"] == 120 * 12
    assert row["threshold"] == nextafter(0.0, inf)
    assert row["true_accepts"] == row["false_accepts"] == 13
    assert row["impostor_ties"] == row["impostor_zeros"] == 119 * 13
    assert row["genuine_ties"] == row["genuine_zeros"] == 11 * 13
    assert row["tar"] == 1 / 12
    assert row["far"] == 1 / 120


def test_unfiltered_requires_complete_ordered_finite_inputs():
    labels = np.array([1, 1, 2])
    scores = {key: np.zeros((3, 3)) for key in METHODS}
    check = RateCheck()
    with pytest.raises(ValueError, match="25"):
        check.results()
    with pytest.raises(ValueError, match="order"):
        check.add(1, scores, labels)
    scores["h4"][1, 0] = np.nan
    with pytest.raises(ValueError, match="Non-finite"):
        check.add(0, scores, labels)
    scores["h4"][1, 0] = 0
    check.add(0, scores, labels)
    with pytest.raises(ValueError, match="order"):
        check.add(0, scores, labels)
    with pytest.raises(ValueError, match="counts"):
        check.add(1, scores, np.zeros(3))
