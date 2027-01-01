"""Synthetic reference checks of pooled calibration and low-agreement pair masks."""

import numpy as np
import pytest
from numpy.testing import assert_allclose

from face.studies import quality_boundary as audit


def _unit(x):
    return x / np.linalg.norm(x, axis=-1, keepdims=True)


@pytest.mark.parametrize("cfp", [True, False])
def test_all_pair_slots_match_direct_dot_products(cfp):
    rng = np.random.default_rng(278)
    x, y = (_unit(rng.normal(size=(5, 14 if cfp else 10, 8))) for _ in range(2))
    q = np.linalg.qr(rng.normal(size=(8, 8)))[0]
    center = (x + y @ q) / 2
    if cfp:
        panel = audit._cfp(x, y, q)
        left, right = center[:, 10:], center[:, :10]
    else:
        panel = audit._muct(center, np.linalg.norm(center, axis=-1, keepdims=True))
        left, right = center[:, :5], center[:, 5:]
    assert_allclose(panel.left, np.linalg.norm(left, axis=-1))
    assert_allclose(panel.right, np.linalg.norm(right, axis=-1))
    product = panel.left[:, None, :, None] * panel.right[None, :, None, :]
    dots = np.einsum("iad,jbd->ijab", left, right)
    for score, power in ((panel.cosine, 1), (panel.inverse, 2)):
        assert_allclose(score.reshape(dots.shape), dots / product**power, atol=1e-14)
    assert panel.inverse.max() > 1


def _toy(n, rng):
    a, b = rng.uniform(0.4, 1, (n, 2)), rng.uniform(0.4, 1, (n, 3))
    scores = rng.normal(size=(n, n, 6)).round(2)
    return audit.Panel(
        a,
        b,
        scores,
        scores / (a[:, None, :, None] * b[None, :, None, :]).reshape(n, n, 6),
    )


def test_one_quantile_for_images_one_cut_per_method_and_both_splits():
    rng = np.random.default_rng(351)
    cal, check = _toy(38, rng), _toy(42, rng)
    floor = np.percentile(np.r_[cal.left.ravel(), cal.right.ravel()], 10)
    # A score exactly on the agreement boundary belongs to the other group.
    check.left[0, 0] = floor
    rows, dist = audit.summarize("toy", "raw", ("a", "b"), cal, check)
    assert len(rows) == 12 and len(dist) == 6
    assert all(row["cal_q10"] == floor for row in rows + dist)
    for split, panel in (("cal", cal), ("test", check)):
        pooled = next(r for r in dist if r["split"] == split and r["role"] == "all")
        assert pooled["images"] == 5 * len(panel.left)
        assert (
            pooled["low_images"]
            == (panel.left < floor).sum() + (panel.right < floor).sum()
        )
        for method in ("cosine", "inverse"):
            neg = getattr(cal, method)[~np.eye(len(cal.left), dtype=bool)].ravel()
            cut = np.sort(neg)[::-1][len(neg) // 1000]
            groups = {g: ([], []) for g in ("all", "low", "other")}
            for i, x in enumerate(panel.left):
                for j, y in enumerate(panel.right):
                    for a, r in enumerate(x):
                        for b, s in enumerate(y):
                            score = getattr(panel, method)[i, j, a * len(y) + b]
                            tag = "low" if min(r, s) < floor else "other"
                            for g in (tag, "all"):
                                groups[g][int(i != j)].append(score)
            for group, (pos, neg) in groups.items():
                row = next(
                    r
                    for r in rows
                    if (r["split"], r["method"], r["stratum"]) == (split, method, group)
                )
                assert row["cal_threshold"] == cut
                assert row["genuine"] == len(pos) and row["impostors"] == len(neg)
                assert row["tp"] == (np.array(pos) > cut).sum()
                assert row["fa"] == (np.array(neg) > cut).sum()
                assert row["tar"] == row["tp"] / len(pos)
                assert row["fmr"] == row["fa"] / len(neg)
                tail = sorted(neg, reverse=True)
                k = len(neg) // 1000
                assert row["stratum_cut_1000"] == tail[k]
                assert_allclose(row["neg_top_mean_1000"], np.mean(tail[:k]))


def test_empty_strata_distinct_from_zero_accepts():
    r = np.ones((4, 2))
    scores = np.ones((4, 4, 4))
    panel = audit.Panel(r, r, scores, scores)
    rows, _ = audit.summarize("toy", "raw", ("first", "last"), panel, panel)
    for row in rows:
        assert row["tp"] == row["fa"] == 0
        if row["stratum"] == "low":
            assert row["genuine"] == row["impostors"] == 0
            assert row["fmr"] == row["tar"] == row["stratum_cut_1000"] == ""
        else:
            assert row["fmr"] == row["tar"] == 0
    with pytest.raises(ValueError, match="Scores"):
        audit.Panel(r, r, scores, scores[:, :, :3])
