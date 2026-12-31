import numpy as np
import pytest
from face.reviews.teacher_study.analysis.benchmark import cutoff
from face.reviews.teacher_study.analysis.cfp import Panel, scores, unit
from face.reviews.teacher_study.analysis.rectangle import decisions as v1
from face.reviews.teacher_study.analysis.rosters import decisions, partitions, run


def test_roles_are_paired_and_disjoint():
    splits = list(partitions())
    assert len(splits) == 13
    np.testing.assert_array_equal(np.concatenate(splits[0]), np.arange(204))
    for a, b in splits:
        assert len(a) == len(b) == 102
        np.testing.assert_array_equal(np.sort(np.r_[a, b]), np.arange(204))
    for i in range(1, 13, 2):
        np.testing.assert_array_equal(splits[i], splits[i + 1][::-1])


@pytest.mark.parametrize("denom", [18, 6])
def test_ranks_against_explicit_augmented_matrix(denom):
    rng = np.random.default_rng(519)
    cal, q, e, t = (
        rng.integers(0, 17, size=(4, m, n)) for m, n in [(4, 5), (3, 5), (4, 2), (3, 2)]
    )
    out = decisions(cal, q, e, t, denom)
    k = 30 // denom
    for d, i, j in np.ndindex(t.shape):
        x = t[d, i, j]
        matrix = np.block(
            [[cal[d], e[d, :, j : j + 1]], [q[d, i : i + 1], np.array([[x]])]]
        )
        assert out["fixed"][d, i, j] == ((cal[d] >= x).sum() <= 20 // denom)
        assert out["pooled"][d, i, j] == ((cal >= x).sum() <= 80 // denom)
        assert out["cal_rank"][d, i, j] == ((cal[d] >= x).sum() < k)
        rect = (matrix >= x).sum() <= k
        assert out["rect"][d, i, j] == rect
        if k > 1:
            top = x > matrix[:-1, -1].max()
            assert out["intersect"][d, i, j] == (rect and top)
            assert out["refill"][d, i, j] == (top and (matrix.max(0) >= x).sum() <= k)


def test_one_slot_and_tie_distinguish_fixed_from_rank_and_rectangle():
    cal = np.zeros((1, 102, 102))
    cal[0, 0, 0] = 9
    t = np.array([[[8, 9, 10, 11]]])
    q = np.zeros((1, 1, 102))
    e = np.zeros((1, 102, 4))
    e[0, 1, 2] = 10
    masks = decisions(cal, q, e, t, 10000)
    assert masks["fixed"].all()
    np.testing.assert_array_equal(masks["cal_rank"].ravel(), [0, 0, 1, 1])
    np.testing.assert_array_equal(masks["rect"].ravel(), [0, 0, 0, 1])
    e[0, 0, 0] = np.nan
    with pytest.raises(ValueError, match="Nonfinite"):
        decisions(cal, q, e, t, 10000)


def test_run_replays_v1_and_freezes_the_test_roster():
    rng = np.random.default_rng(9633)
    p = Panel(unit(rng.normal(size=(310, 14, 12))), rng.uniform(-80, 80, (310, 14)))
    out = run({"fake": p})
    z, _ = scores(p[:100], p[100:], "profile")
    assert len(out) == 3 * (13 * (4 + 6) + 2)
    for row in out:
        assert row["genuine"] == 72 and row["impostors"] == 360
        if row["roster"] != 0:
            assert row["rule"] != "pooled204"
            continue
        assert row["fixed"] == row["lost"] == row["changed_fa"] == 0
        values = z[row["method"]]
        if row["rule"] == "pooled204":
            masks = values[:, :, 204:, 204:] > cutoff(
                values[:, :, :204, :204], row["denom"]
            )
        elif row["rule"] in ("rect", "fixed"):
            masks = np.stack(
                [v1(x, 102, 102, row["denom"])[row["rule"]] for d in values for x in d]
            )
        else:
            continue
        assert masks.diagonal(axis1=-2, axis2=-1).sum() == row["tp"]
        assert masks.sum() == row["fa"] + row["tp"]


@pytest.mark.parametrize("denom", [1000, 10000])
def test_102_by_102_single_slot_control(denom):
    # Construct scores straddling the k-th largest control. The middle
    # candidate loses only because its own query row adds one larger value.
    k = 103**2 // denom
    cal = np.arange(102**2).reshape(1, 102, 102)
    boundary = cal.max() - k + 1
    q = np.zeros((1, 1, 102))
    e = np.zeros((1, 102, 3))
    t = np.array([[[boundary - 0.5, boundary + 0.5, boundary + 0.9]]])
    q[0, 0, 0] = boundary + 0.8
    masks = decisions(cal, q, e, t, denom)
    assert masks["fixed"].all()
    np.testing.assert_array_equal(masks["cal_rank"].ravel(), [0, 1, 1])
    np.testing.assert_array_equal(masks["rect"].ravel(), [0, 0, 1])
