import numpy as np
import pytest

from face.studies.motion_placebo import (
    diagnostics,
    directions,
    orders,
    rosters,
    summarize,
)
from face.studies.pose_templates import unit


def test_original_frames_reused_across_templates_without_replacement():
    groups = [
        [(np.arange(6), np.arange(6, 9))],
        [(np.arange(9, 15), np.arange(15, 18))],
    ]
    sampled = rosters(groups, 8)
    assert set(sampled) == {"FP", "FF"}
    for key, ids in sampled.items():
        assert ids.shape == (2, 2, 2)
        assert np.unique(ids).size == ids.size
        np.testing.assert_array_equal(ids, rosters(groups, 8)[key])
    np.testing.assert_array_equal(sampled["FP"][:, :, 0], sampled["FF"][:, :, 0])


def test_ordering_fallback_is_independent_of_protocol_role():
    ids = np.arange(8).reshape(2, 2, 2)
    detector = np.array(
        [
            [0.95, 0],
            [0.8, -0.8],
            [0.7, 0.1],
            [0.9, 0.9],
            [0, 0],
            [0.92, 1],
            [0.78, 0.1],
            [0.78, -0.1],
        ]
    )
    signs = np.array([[-1, 1], [-1, -1]])
    output = {k: (s, counts) for k, s, counts in orders(ids, detector, signs, "FP")}
    np.testing.assert_array_equal(output["confidence"][0], [[1, -1], [-1, -1]])
    np.testing.assert_array_equal(output["abs_nose"][0], [[1, 1], [-1, -1]])
    assert output["confidence"][1] == {
        "ordered_sides": 2,
        "profile_last": 1,
        "ties": 1,
        "missing": 1,
        "ordered_people": 1,
        "one_reversal": 1,
    }
    assert "frontal_to_profile" not in {k for k, _, _ in orders(ids, detector, signs, "FF")}


def test_signs_only_change_the_direction_and_combination():
    z = unit(np.random.default_rng(72).normal(size=(20, 8)))
    ids = np.arange(20).reshape(5, 2, 2)
    mean, change = directions(z, ids)
    flipped = ids.copy()
    flipped[1, 0] = ids[1, 0, ::-1]
    flipped[3, 1] = ids[3, 1, ::-1]
    actual_mean, actual_change = directions(z, flipped)
    np.testing.assert_allclose(actual_mean, mean)
    signs = np.ones((5, 2))
    signs[1, 0] = signs[3, 1] = -1
    result = diagnostics(mean, change, signs)
    assert result == diagnostics(actual_mean, actual_change, np.ones_like(signs))
    summary = list(summarize([dict(model="fake", roster="FP", order="random", **result)]))
    assert summary[0]["decisions"] == 10
    assert result["same_dot"] == pytest.approx(actual_change.diagonal().mean())
    repeated = ids.copy()
    repeated[0, 0, 0] = ids[0, 1, 0]
    with pytest.raises(ValueError, match="more than once"):
        directions(z, repeated)
