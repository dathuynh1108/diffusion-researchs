"""No images or model weights needed for the day-block tests."""

import numpy as np
import pytest

from face.studies import motion_days as study


def test_turn_convention():
    pytest.importorskip("cv2")
    assert study.turn_degrees([0, np.pi / 6, 0]) == pytest.approx(-30)
    assert study.turn_degrees([0.21, 0, 0]) == pytest.approx(0)


def test_trimmed_endpoints_and_inclusive_angle():
    def pair(angles):
        return study.endpoints([study.Frame(str(i), x, np.zeros(2)) for i, x in enumerate(angles)])

    assert pair(range(9)) is None
    assert pair([-90, *range(8), 90]) is None
    lo, hi = pair([-45, -6, 0, 0, 0, 0, 0, 0, 4, 45])
    assert (lo.turn, hi.turn) == (-6, 4)


def test_whole_day_splits_keep_people_aligned():
    keys = [(0, 4), (0, 1), (0, 3), (0, 2), (0, 5), (1, 1), (2, 9), (2, 1)]
    blocks = study.split(keys)
    assert blocks == [([1, 3], [0, 4]), ([7], [6])]
    assert study.split(keys, edge=True) == [([1], [4]), ([7], [6])]
    w = study.pooling(blocks, len(keys))
    assert np.allclose(w.sum(-1), 1)
    assert np.count_nonzero(w.sum((0, 1))) == 6
    with pytest.raises(ValueError, match="Repeated day"):
        study.split(keys + [keys[0]])


def test_shared_mean_individual_change_and_global_reversal():
    directions = np.eye(9)[:8].repeat(2, axis=0)
    common = np.eye(9)[-1]
    z = np.stack([common - directions, common + directions], axis=1) / np.sqrt(2)
    keys = [(i, day) for i in range(8) for day in range(2)]
    scores = study.evaluate(z, keys, np.ones(16), False, 50)["scores"]
    assert scores["mean"]["rank1"] == pytest.approx(1 / 8)
    assert scores["change"]["rank1"] == 1
    assert scores["change"]["same"] > scores["shuffled_order"]["same"]
    reversed_scores = study.evaluate(z[:, ::-1], keys, -np.ones(16), False, 50)
    assert scores == reversed_scores["scores"]


def test_orientation_is_macro_with_tie_credit_and_no_self_in_shared_reference():
    x, y = np.eye(2)
    diff = np.stack([x, x, y, y, -y, -y])
    z = np.stack([-diff, diff], axis=1)
    keys = [(0, 0), (0, 1)] + [(1, i) for i in range(4)]
    result = study.orientation(z, keys)
    assert result == {
        "late_days": 3,
        "own": 0.5,
        "other": 0.5,
        "shared": 0.5,
        "own_beats_shared": 1,
        "own_ties_shared": 0,
    }


def test_single_day_draws_independent_of_input_row_order():
    rng = np.random.default_rng(15)
    z = rng.normal(size=(32, 2, 20))
    keys = [(i, d) for i in range(8) for d in range(4)]
    conf = rng.normal(size=len(keys))
    expected = study.single_days(z, keys, conf, draws=5)
    order = np.arange(32).reshape(8, 4)[:, ::-1].ravel()
    assert expected == study.single_days(z[order], [keys[i] for i in order], conf[order], draws=5)
