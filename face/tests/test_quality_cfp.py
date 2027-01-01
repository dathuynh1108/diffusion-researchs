"""Toy embeddings only. Independently reconstruct split use and ROC decisions."""

import numpy as np
import pytest

from face.reviews.teacher_study.analysis import compact_eval, single_stats
from face.reviews.teacher_study.analysis.cfp import unit
from face.studies import metric_head
from face.studies import quality_cfp as study


@pytest.fixture(scope="module")
def panel():
    rng = np.random.default_rng(8596)

    def group(n, views):
        return unit(rng.normal(size=(n, 1, 16)) + rng.normal(size=(n, views, 16)))

    return [group(24, 3), group(27, 4)], group(60, 14)


def test_adaptation_sees_only_development_all_views(panel, monkeypatch):
    groups, z = panel
    adapt = study.quality_loss.adapt
    calls = []

    def checked(head, photos):
        np.testing.assert_array_equal(photos, z[20:40])
        expected = metric_head.fit(groups, width=16)["full"]
        np.testing.assert_array_equal(head.matrix, expected.matrix)
        fitted = adapt(head, photos)
        swapped = adapt(head, photos[:, ::-1])
        np.testing.assert_allclose(fitted.matrix, swapped.matrix, atol=1e-6)
        np.testing.assert_array_equal(fitted.offset, head.offset)
        assert not np.allclose(fitted.matrix, head.matrix)
        calls.append(photos.shape)
        return fitted

    monkeypatch.setattr(study.quality_loss, "adapt", checked)
    rows, contrasts = study.verify(groups, z, reps=11)
    assert calls == [(20, 14, 16)]
    assert len(rows) == len(contrasts) == 3
    assert all(np.isscalar(v) for row in rows + contrasts for v in row.values())


def test_conditional_intervals_cutoffs_and_decisions(panel):
    groups, z = panel
    reps = 73
    rows, contrasts = study.verify(groups, z, reps=reps)
    cal, dev, check = np.split(z, 3)
    models = study.heads(groups, dev)
    assert {r["method"] for r in rows} == set(models) == {"raw", "graph", "graph_loss"}
    np.testing.assert_allclose(models["raw"].encode(check), check, atol=2e-7)
    off = ~np.eye(len(check), dtype=bool)
    decisions, draws = {}, {}
    for row in rows:
        method = row["method"]
        head = models[method]
        ref = compact_eval.scores(head.encode(cal))
        s = compact_eval.scores(head.encode(check))
        positive = s[:, ~off].ravel()
        negatives = np.sort(s[:, off].ravel())[::-1]
        assert row["genuine"] == 800 and row["impostors"] == 15200
        assert row["true_bottom20"] == pytest.approx(np.sort(positive)[:160].mean())
        assert row["neg_top_mean_1000"] == pytest.approx(negatives[:15].mean())
        draws[method] = single_stats.summarize(s, reps=reps, seed=7513)
        assert row["log_tar"] == draws[method]["log_tar"][0]
        for d in (10000, 1000):
            k = len(negatives) // d
            t = np.sort(ref[:, off].ravel())[-k - 1]
            assert row[f"threshold_{d}"] == t
            assert row[f"fixed_fmr_{d}"] == (s[:, off] > t).mean()
            assert row[f"fixed_tar_{d}"] == (positive > t).mean()
            accepted = s > negatives[k]
            decisions[method, d] = accepted[:, ~off], accepted[:, off]
            assert row[f"tp_{d}"] == accepted[:, ~off].sum()
            assert row[f"fa_{d}"] == accepted[:, off].sum() == k
            endpoints = np.argwhere(accepted & off)[:, 1:].ravel()
            share = np.sort(np.bincount(endpoints))[-2:].sum() / len(endpoints)
            assert row[f"fa_top10_share_{d}"] == share
    for row in contrasts:
        a, b = row["lhs"], row["rhs"]
        for key in ("log_tar", "tar_1000", "tar_10000"):
            delta = draws[a][key] - draws[b][key]
            assert row[key + "_delta"] == delta[0]
            np.testing.assert_allclose(
                [row[key + "_low"], row[key + "_high"]],
                np.quantile(delta[1:], [0.025, 0.975]),
            )
        for d in (10000, 1000):
            hits, false = decisions[a, d]
            old_hits, old_false = decisions[b, d]
            assert row[f"gained_{d}"] == (hits & ~old_hits).sum()
            assert row[f"lost_{d}"] == (old_hits & ~hits).sum()
            assert row[f"fa_added_{d}"] == (false & ~old_false).sum()
            assert row[f"fa_removed_{d}"] == (old_false & ~false).sum()


def test_calibration_changes_only_transferred_cutoffs(panel):
    groups, z = panel
    changed = z.copy()
    changed[:20, 10:] *= -1
    a, left = study.verify(groups, z, reps=20)
    b, right = study.verify(groups, changed, reps=20)
    assert left == right and a != b
    for x, y in zip(a, b, strict=True):
        assert x["threshold_1000"] != y["threshold_1000"]
        assert all(
            x[k] == y[k] for k in x if not k.startswith(("fixed_", "threshold_"))
        )


def test_reject_wrong_group_or_view_count(panel):
    groups, z = panel
    with pytest.raises(ValueError, match="three and four"):
        study.verify(groups[::-1], z)
    with pytest.raises(ValueError, match="14 views"):
        study.verify(groups, z[:, :-1])
