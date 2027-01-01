"""Exhaustive references for transferred mirror errors on synthetic inputs."""

import numpy as np
import pytest
from numpy.testing import assert_allclose

from face.studies import quality_mirror_risk as risk


def _unit(x):
    return x / np.linalg.norm(x, axis=-1, keepdims=True)


def _dense(data, axis):
    x, flip = map(_unit, data)
    c = (x + flip) / 2
    r = np.linalg.norm(c, axis=2, keepdims=True)
    d = c / r
    b = 0.5 * r**2
    vectors = {
        "single": x,
        "cosine": d,
        "angular": _unit(b * d + np.sqrt(1 - b**2) * axis),
        "power2": d / r**2,
    }
    i, j = np.triu_indices(r.size, 1)
    scores = {}
    for key, z in vectors.items():
        flat = z.reshape(r.size, -1)
        scores[key] = (flat @ flat.T)[i, j]
    return r.ravel(), scores, i, j


def test_transfer_matches_every_unordered_pair_for_all_four_methods():
    rng = np.random.default_rng(146)
    axis = _unit(rng.normal(size=24))

    def panel(n):
        center = rng.normal(size=(n, 1, 24))
        return tuple(
            _unit(rng.normal(size=(n, 5, 24)) + 0.5 * center) for _ in range(2)
        )

    val, test = panel(30), panel(41)
    rows = list(risk.evaluate(42, val, test, axis))
    assert len(rows) == 4 * 2 * 2 * 4
    cal, check = (_dense(data, axis) for data in (val, test))
    floor = np.quantile(cal[0], 0.10)
    for row in rows:
        key = row["method"]
        denom = row["denominator"]
        r, scores, i, j = cal if row["split"] == "cal" else check
        assert_allclose(row["cal_q10"], floor)
        assert row["low_images"] == (r < floor).sum()
        impostors = cal[1][key][cal[2] // 5 != cal[3] // 5]
        cut = np.sort(impostors)[::-1][len(impostors) // denom]
        assert_allclose(row["threshold"], cut, atol=1e-13, rtol=0)
        if key == "power2":
            assert cut > 1
        group = {
            "neither": (r[i] >= floor) & (r[j] >= floor),
            "one_low": (r[i] < floor) ^ (r[j] < floor),
            "both_low": (r[i] < floor) & (r[j] < floor),
            "all": np.ones(len(i), dtype=bool),
        }[row["stratum"]]
        genuine = i // 5 == j // 5
        accepted = scores[key] > cut
        for mask, total, hits, rate in (
            (genuine, "genuine", "tp", "tar"),
            (~genuine, "impostors", "fa", "fmr"),
        ):
            n = (mask & group).sum()
            observed = (accepted & mask & group).sum()
            assert row[total] == n
            assert row[hits] == observed
            assert row[rate] == (observed / n if n else "")
        errors = (~genuine & accepted).sum()
        assert row["fa_share"] == (row["fa"] / errors if errors else "")


def test_mask_ties_and_unrepresented_strata():
    z = np.ones((6, 5, 1))
    rows = list(risk.evaluate(42, (z, z), (z, z), np.ones(1)))
    for row in rows:
        assert row["cal_q10"] == 1 and row["low_images"] == 0
        assert row["fa"] == row["tp"] == 0
        assert row["fa_share"] == ""
        if row["stratum"] in ("both_low", "one_low"):
            assert row["genuine"] == row["impostors"] == 0
            assert row["fmr"] == row["tar"] == ""
        else:
            assert row["tar"] == row["fmr"] == 0


def test_cut_far_below_tail_counts_both_endpoints_across_blocks():
    z = np.ones((39, 5, 1))
    low = np.zeros((39, 5), dtype=bool)
    low[:, 0] = True
    rows = list(risk._counts(z, low, np.array([0.5, 1.0])))
    pairs = 39 * 38 // 2
    for row in rows:
        name = row["stratum"]
        assert (
            row["impostors"]
            == pairs * {"neither": 16, "one_low": 8, "both_low": 1, "all": 25}[name]
        )
        assert (
            row["genuine"]
            == 39 * {"neither": 6, "one_low": 4, "both_low": 0, "all": 10}[name]
        )
        assert row["fa"] == (row["impostors"] if row["threshold"] < 1 else 0)
    with pytest.raises(ValueError, match="Boolean"):
        list(risk._counts(z, low.astype(int), np.array([0.5, 1.0])))
    with pytest.raises(ValueError, match="unclipped"):
        risk._scaled(z * 8, 8)


def test_mean_rate_is_not_weighted_by_the_size_of_each_seed_stratum():
    rows = []
    for seed, total in zip((42, 43, 44, 45), (10, 20, 30, 40), strict=True):
        rows.append(
            {
                "seed": seed,
                "split": "test",
                "method": "single",
                "denominator": 1000,
                "stratum": "one_low",
                "images": 100,
                "low_images": 10,
                "cal_q10": 0.7,
                "genuine": 10,
                "tp": 6,
                "tar": 0.6,
                "impostors": total,
                "fa": 1,
                "fmr": 1 / total,
                "fa_share": 0.1,
            }
        )
    (row,) = risk._summary(rows)
    assert row["sum_fa"] == 4 and row["sum_impostors"] == 100
    assert row["mean_fmr"] == pytest.approx((1 / 10 + 1 / 20 + 1 / 30 + 1 / 40) / 4)
    with pytest.raises(ValueError, match="seed"):
        list(risk._summary(rows[:-1]))
