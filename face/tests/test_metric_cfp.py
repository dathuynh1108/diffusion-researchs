"""Synthetic checks only. No LFW or CFP blocks are read."""

from pathlib import Path

import numpy as np
import pytest
from numpy.testing import assert_allclose, assert_array_equal

from face.reviews.teacher_study.analysis.cfp import Panel, unit
from face.reviews.teacher_study.analysis.compact_eval import scores
from face.reviews.teacher_study.analysis.compact_teacher import references
from face.reviews.teacher_study.analysis.single_stats import summarize
from face.studies import metric_cfp


def _views(rng, owners, shots, dim):
    return unit(
        rng.normal(size=(owners, 1, dim)) + rng.normal(size=(owners, shots, dim))
    )


@pytest.fixture(scope="module")
def projected():
    rng = np.random.default_rng(458)
    groups = [_views(rng, n, m, 16) for n, m in ((12, 3), (17, 4))]
    return groups, metric_cfp.heads(groups, width=8), _views(rng, 54, 14, 16)


def test_same_lfw_subjects_and_original_single_controls(projected):
    groups, models, _ = projected
    assert set(models) == {
        "graph",
        "pca",
        "wccn",
        "shuffle",
        "raw",
        "lda1",
        "full",
        "full_wccn",
        "full_shuffle",
    }
    for name, matrix, center in references(groups, 8):
        if name in ("raw", "lda1"):
            assert_array_equal(models[name].matrix, matrix.astype(np.float32))
            assert_array_equal(models[name].offset, center.astype(np.float32))
    assert not np.allclose(models["graph"].matrix, models["shuffle"].matrix)
    with pytest.raises(ValueError, match="three and four"):
        metric_cfp.heads([groups[0][:, :2], *groups], width=8)


def test_cutoffs_splits_and_paired_owner_percentiles(projected):
    _, models, z = projected
    reps = 43
    points, differences = metric_cfp.verify(z, models, reps=reps)
    assert len(points) == 18 and len(differences) == 9
    owners = 18
    off_diagonal = ~np.eye(owners, dtype=bool)
    draws = {}
    for row in points:
        name = row["method"]
        assert row["genuine"] == 40 * owners
        assert row["impostors"] == 40 * owners * (owners - 1)
        cal = scores(models[name].encode(z[:owners]))
        start = owners if row["split"] == "development" else 2 * owners
        test = z[start : start + owners]
        target = scores(models[name].encode(test))
        for d in (1000, 10000):
            budget = row["impostors"] // d
            t = np.sort(cal[:, off_diagonal].ravel())[-budget - 1]
            assert row[f"threshold_{d}"] == t
            assert row[f"fixed_fa_{d}"] == (target[:, off_diagonal] > t).sum()
            assert row[f"fixed_tp_{d}"] == (target[:, ~off_diagonal] > t).sum()
            assert row[f"fa_{d}"] == budget
        if row["split"] == "check":
            draws[name] = summarize(target, reps=reps, seed=7513)
            assert row["log_tar"] == draws[name]["log_tar"][0]
    assert {r["rhs"] for r in differences} == set(models) - {"graph"}
    for row in differences:
        assert row["split"] == "check" and row["lhs"] in ("graph", "full")
        for key in ("log_tar", "tar_1000", "tar_10000"):
            delta = draws[row["lhs"]][key] - draws[row["rhs"]][key]
            assert_allclose(row[key + "_delta"], delta[0])
            assert_allclose(
                [row[key + "_low"], row[key + "_high"]],
                np.quantile(delta[1:], [0.025, 0.975]),
            )


def test_development_cannot_change_final_contrasts(projected):
    _, models, z = projected
    changed = z.copy()
    changed[18:36, 10:] *= -1
    before, base_ci = metric_cfp.verify(z, models, reps=12)
    after, changed_ci = metric_cfp.verify(changed, models, reps=12)
    assert before != after and base_ci == changed_ci
    assert [r for r in before if r["split"] == "check"] == [
        r for r in after if r["split"] == "check"
    ]


def test_two_encoder_aggregate_exports_without_singletons_or_pairs(monkeypatch):
    rng = np.random.default_rng(937)
    train, test, exports = {}, {}, {}
    for encoder in ("cnn", "vit"):
        # Invalid placeholders catch accidental reuse of either smaller group.
        train[encoder] = [None, None, _views(rng, 36, 3, 136), _views(rng, 53, 4, 136)]
        test[encoder] = Panel(_views(rng, 27, 14, 136), np.full((27, 14), np.nan))
    monkeypatch.setattr(metric_cfp, "training", lambda root: train)
    monkeypatch.setattr(metric_cfp, "load", lambda root: test)

    def collect(path, rows):
        exports[path.name] = rows

    monkeypatch.setattr(metric_cfp, "write", collect)
    metric_cfp.run(Path("train"), Path("check"), Path("aggregate"))
    assert len(exports["scores.csv"]) == 36
    assert len(exports["contrasts.csv"]) == 18
    for rows in exports.values():
        assert {row["encoder"] for row in rows} == {"cnn", "vit"}
        for row in rows:
            assert (row["train_owners"], row["train_images"]) == (89, 320)
            assert row["k"] == 128
            assert all(np.isscalar(value) for value in row.values())
    for row in exports["scores.csv"]:
        assert row["width"] == (
            136 if row["method"] == "raw" or row["method"].startswith("full") else 128
        )
    assert all(row["draws"] == 2000 for row in exports["contrasts.csv"])
