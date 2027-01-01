"""Dense all-pair reference for the exploratory score controls."""

import numpy as np
import pytest
from numpy.testing import assert_allclose, assert_array_equal

from face.studies import image_verify, quality_fusion, quality_study
from face.studies import quality_ablation as study


def _unit(z):
    return z / np.linalg.norm(z, axis=-1, keepdims=True)


def _panel(seed, n=39, v=5, d=13):
    rng = np.random.default_rng(seed)
    direction = _unit(rng.normal(size=(n, 1, d)) + rng.normal(size=(n, v, d)))
    agreement = rng.uniform(0.6, 0.97, (n, v, 1))
    return direction * agreement, agreement


def _dense(c, r, combine, a):
    n, v, d = c.shape
    x = _unit(c).reshape(-1, d)
    i, j = np.triu_indices(n * v, 1)
    scores = (x @ x.T)[i, j] + a * (1 - combine(r.ravel()[i], r.ravel()[j]))
    left, right = i // v, j // v
    same = left == right
    return scores, left, right, same


def _rates(pairs, w):
    scores, left, right, same = pairs
    pos = np.repeat(scores[same], w[left[same]])
    neg = np.repeat(scores[~same], (w[left] * w[right])[~same])
    neg = np.sort(neg)[::-1]
    ranks = np.searchsorted(-neg, -pos, side="right")
    area = -np.log10(np.clip(1000 * ranks / len(neg), 0.1, 1)).mean()
    return pos, neg, ranks, area


@pytest.mark.parametrize("combine,a", [(np.minimum, 4.0), (np.multiply, 0.52)])
def test_unclipped_additive_controls_with_weighted_owners(combine, a):
    val, test = _panel(128), _panel(231, n=43)
    v, t = image_verify._draws(39, 43, 8, 7851, 5)
    area, cuts = study.additive(*val, combine, a, v[:1])
    _, cal, _, expected = _rates(_dense(*val, combine, a), v[0])
    assert area == pytest.approx(expected)
    assert cal[0] > 1
    assert_allclose(cuts, cal[len(cal) // np.array([1000, 10000])])
    point, areas = study.additive(*test, combine, a, t, cuts)
    dense = _dense(*test, combine, a)
    assert_allclose(areas, [_rates(dense, w)[-1] for w in t], atol=1e-14)
    pos, neg, ranks, _ = _rates(dense, t[0])
    for denom, cut in zip((1000, 10000), cuts, strict=True):
        assert point[f"tar_{denom}"] == (pos > cut).mean()
        assert point[f"far_{denom}"] == (neg > cut).mean()
        assert point[f"roc_{denom}"] == (ranks <= len(neg) // denom).mean()
    # Force the transferred-cut path to expand well beyond the first retained tail.
    point, _ = study.additive(*test, combine, a, t, [-10, -10])
    assert point["far_1000"] == point["far_10000"] == 1


def test_coefficient_zero_reproduces_cosine_and_calibration_ties():
    val, test = _panel(12), _panel(17)
    draws = image_verify._draws(39, 39, 7, 7845, 5)
    _, cuts = study.additive(*val, np.minimum, 0, draws[0][:1])
    point, area = study.additive(*test, np.minimum, 0, draws[1], cuts)
    ref, ref_area = quality_study.measure(
        val[0] / val[1], test[0] / test[1], draws, scale=8
    )
    assert point == pytest.approx(ref)
    assert_allclose(area, ref_area, atol=1e-14)
    # Constant norm leaves all candidate scores identical, so retain zero.
    c, r = val
    rows, selected = study.choose((c / r, np.ones_like(r)), draws[0], 0.4)
    assert selected["add_min"][2] == 0
    assert selected["add_product"][2] == 0.4
    assert sum(row["selected"] for row in rows) == 2


def test_powers_on_mean_and_aligned_cosines_and_threshold_identity():
    rng = np.random.default_rng(310)
    arrays = [_unit(rng.normal(size=(5, 3, 7))) for _ in range(4)]
    maps = [np.linalg.qr(rng.normal(size=(7, 7)))[0] for _ in arrays]
    c, r = quality_fusion.consensus(arrays, maps)
    models = dict(study.variants(arrays, c, r))
    raw = [x.reshape(-1, 7) for x in arrays]
    mean = np.mean([x @ x.T for x in raw], axis=0)
    aligned = _unit(c).reshape(-1, 7)
    cosine = aligned @ aligned.T
    rr = np.outer(r, r)
    for k in range(3):
        for tag, score in ((f"raw_C{k + 1}", cosine), (f"raw_S{k}", mean)):
            x = models[tag].reshape(len(cosine), -1)
            assert_allclose(x @ x.T, score / rr**k, atol=1e-12)
    tau = 0.42
    assert_array_equal(cosine + tau * (1 - rr) > tau, cosine / rr > tau)


def test_minimum_control_uses_validation_optimum():
    val = _panel(218)
    rows, selected = study.choose(val, np.ones((1, 39), dtype=np.int64), 0.37)
    candidates = [row for row in rows if row["method"] == "add_min"]
    assert tuple(row["coefficient"] for row in candidates) == study.GRID
    best = max(candidates, key=lambda row: row["val_log_tar"])
    assert selected["add_min"][2] == best["coefficient"]
