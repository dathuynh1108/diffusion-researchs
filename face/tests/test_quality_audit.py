"""Compare the streaming quality audit with full synthetic image grids."""

import numpy as np
import pytest
from numpy.testing import assert_allclose

from face.studies import image_verify, quality_audit


def _reference(x):
    n, v, d = x.shape
    z = x.astype(np.float64).reshape(-1, d)
    z /= np.linalg.norm(z, axis=1, keepdims=True)
    i, j = np.triu_indices(n * v, 1)
    scores = np.clip((z @ z.T)[i, j], -1, 1)
    genuine = i // v == j // v
    pos = scores[genuine]
    neg = np.sort(scores[~genuine])[::-1]
    low = np.sort(pos)[: int(np.ceil(len(pos) / 5))].mean()
    stats = {"true_mean": pos.mean(), "true_bottom20": low}
    accepted = {}
    for d in (1000, 10000):
        k = len(neg) // d
        cut = neg[k]
        hit = scores > cut
        tp = set(np.flatnonzero(genuine & hit))
        fa = set(np.flatnonzero(~genuine & hit))
        accepted[d] = tp, fa
        counts = [0] * n
        for pair in fa:
            counts[i[pair] // v] += 1
            counts[j[pair] // v] += 1
        top = sorted(counts, reverse=True)[: int(np.ceil(n / 10))]
        stats[f"fa_top10_share_{d}"] = sum(top) / (2 * len(fa)) if fa else np.nan
        stats[f"cutoff_{d}"] = cut
        stats[f"neg_top_mean_{d}"] = neg[:k].mean() if k else np.nan
        stats[f"tp_{d}"] = len(tp)
        stats[f"fa_{d}"] = len(fa)
    stats["gap"] = low - stats["neg_top_mean_1000"]
    return stats, accepted


@pytest.mark.parametrize("views", [5, 8])
def test_full_grid_same_decisions_and_concentration_across_blocks(views, monkeypatch):
    monkeypatch.setattr(image_verify, "_BLOCK", 3)
    rng = np.random.default_rng(174)
    x = rng.normal(size=(47, views, 20)) + rng.normal(size=(47, 1, 20))
    raw = x / np.linalg.norm(x, axis=2, keepdims=True)
    y = x[:, :, :16] + 0.15 * rng.normal(size=(47, views, 16))
    candidate = (y / np.linalg.norm(y, axis=2, keepdims=True)).astype(np.float32)
    got = quality_audit.compare(raw, candidate)
    assert all(np.isscalar(v) for v in got.values())
    assert got["owners"] == 47 and got["views"] == views
    assert got["top10_count"] == 5
    assert got["genuine"] == 47 * views * (views - 1) // 2
    assert got["impostors"] == 47 * 23 * views**2
    before, old = _reference(raw)
    after, new = _reference(candidate)
    for key, value in before.items():
        assert_allclose(got[f"raw_{key}"], value, rtol=0, atol=1e-14)
        assert_allclose(got[f"candidate_{key}"], after[key], rtol=0, atol=1e-14)
        assert_allclose(got[f"delta_{key}"], after[key] - value, rtol=0, atol=1e-14)
    for d in (1000, 10000):
        old_tp, old_fa = old[d]
        new_tp, new_fa = new[d]
        assert got[f"budget_{d}"] == got["impostors"] // d
        assert got[f"gained_{d}"] == len(new_tp - old_tp)
        assert got[f"lost_{d}"] == len(old_tp - new_tp)
        assert got[f"fa_overlap_{d}"] == len(old_fa & new_fa)
        assert got[f"fa_added_{d}"] == len(new_fa - old_fa)
        assert got[f"fa_removed_{d}"] == len(old_fa - new_fa)


def test_strict_boundary_ties_and_image_level_overlap():
    raw = np.eye(165).reshape(33, 5, 165)
    candidate = raw.copy()
    # Exactly one FA per method on the same two owners but distinct images.
    raw[0, 0] = raw[-1, 0]
    candidate[0, 1] = candidate[-1, 1]
    raw[3, 1] = raw[3, 0]
    candidate[4, 2] = candidate[4, 4]
    got = quality_audit.compare(raw, candidate)
    assert got["budget_1000"] == 13 and got["budget_10000"] == 1
    for d in (1000, 10000):
        assert got[f"raw_cutoff_{d}"] == 0
        assert got[f"raw_neg_top_mean_{d}"] == 1 / got[f"budget_{d}"]
        assert got[f"raw_fa_{d}"] == got[f"candidate_fa_{d}"] == 1
        assert got[f"raw_fa_top10_share_{d}"] == 1
        assert got[f"gained_{d}"] == got[f"lost_{d}"] == 1
        assert got[f"fa_overlap_{d}"] == 0
    identical = quality_audit.compare(raw, raw)
    assert identical["fa_overlap_1000"] == 1
    assert identical["gained_1000"] == identical["lost_1000"] == 0


@pytest.mark.parametrize("n", [2, 22])
def test_no_false_accepts_and_empty_budget(n):
    x = np.ones((n, 8, 1))
    got = quality_audit.compare(x, x)
    for d in (1000, 10000):
        assert got[f"raw_cutoff_{d}"] == 1
        assert got[f"raw_tp_{d}"] == got[f"raw_fa_{d}"] == 0
        assert np.isnan(got[f"raw_fa_top10_share_{d}"])
        if n == 2:
            assert got[f"budget_{d}"] == 0
            assert np.isnan(got[f"raw_neg_top_mean_{d}"])
            assert np.isnan(got["raw_gap"])
        else:
            assert got[f"raw_neg_top_mean_{d}"] == 1
            assert got["raw_gap"] == 0


def test_reject_misaligned_nonunit_and_unsupported_panels():
    x = np.ones((3, 5, 1))
    for bad in (x[0], x[:2], x[:, :, :0], x.astype(complex), x * 0.5, x * np.nan):
        with pytest.raises(ValueError):
            quality_audit.compare(x, bad)
    for bad in (x[:1], x[:, :4]):
        with pytest.raises(ValueError):
            quality_audit.compare(bad, bad)
