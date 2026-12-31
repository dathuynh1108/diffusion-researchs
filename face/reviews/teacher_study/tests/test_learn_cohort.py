"""Synthetic checks only. No biometric cache access."""

import numpy as np
import pytest
from face.reviews.teacher_study.analysis.cfp import Panel, unit
from face.reviews.teacher_study.analysis.learn_cohort import (
    _leave_two_out,
    fit,
    matrices,
    run,
    score,
)
from face.reviews.teacher_study.analysis.transfer import run as transfer
from numpy.testing import assert_allclose


@pytest.fixture(scope="module")
def data():
    rng = np.random.default_rng(99042)
    owners = rng.normal(size=(474, 1, 16))
    z = unit(owners + rng.normal(size=(474, 14, 16)))
    return Panel(z, np.zeros((474, 14)))


@pytest.fixture(scope="module")
def model(data):
    return fit(data.z[:100])


def test_training_features_hide_both_owners_including_all_pictures():
    z = np.random.default_rng(1).normal(size=(20, 20))
    stats = _leave_two_out(z)
    for i, j in np.ndindex((20, 20)):
        keep = np.delete(z[i], [i, j if j != i else (i + 1) % len(z)])
        top = np.sort(keep)[-10:]
        assert_allclose(stats[i, j], [keep.mean(), keep.std(), top.mean(), top.std()])


def test_query_and_gallery_are_independently_scored(data, model):
    z = data.z[304:310]
    block = matrices(z, model)
    for f, p, i, j in [(0, 2, 3, 1), (3, 0, 2, 2), (1, 3, 1, 4)]:
        pair = score(z[[i], 10 + p], z[[j], f], model)
        for name, s in pair.items():
            assert_allclose(s[0, 0], block[name][f, p, i, j], atol=1e-12)


def test_manual_normalizations_and_learned_head(data, model):
    p, f = data.z[310, 11], data.z[312, 3]
    scores = score(p[None], f[None], model)
    a = np.sort(unit(data.z[:100, :4].mean(1)) @ p)
    b = np.sort(unit(data.z[:100, 10:14].mean(1)) @ f)
    s = p @ f
    for k, name in ((100, "snorm"), (10, "asnorm10")):
        target = np.mean([(s - v[-k:].mean()) / v[-k:].std() for v in (a, b)])
        assert_allclose(scores[name], target)
    assert_allclose(scores["csls10"], 2 * s - a[-10:].mean() - b[-10:].mean())
    features = [s]
    for x in (a, b):
        features.extend((x.mean(), x.std(), x[-10:].mean(), x[-10:].std()))
    for name, (intercept, weights) in model[1].items():
        assert_allclose(scores[name], intercept + weights @ features)
    assert not np.allclose(model[1]["logit"][1], model[1]["hard_logit"][1])


def test_roster_and_transfer_parity(data):
    panel = {"demo": data}
    baseline = {
        (r["rule"], r["denom"]): r
        for r in transfer(panel)
        if r["case"] == "linear" and r["method"] == "baseline"
    }
    rows = run(panel)
    assert len(rows) == 24
    for row in rows:
        original = baseline[row["rule"], row["denom"]]
        assert row["tp"] - original["tp"] == row["fixed"] - row["lost"]
        assert row["genuine"] == 16 * 170
        assert row["impostors"] == 16 * 170 * 169
        assert all(np.isscalar(v) for v in row.values())
        if row["method"] == "baseline":
            assert_allclose(row["threshold"], original["threshold"], atol=1e-12)
            assert row["fa"] == original["fa"] and row["tp"] == original["tp"]
        if row["rule"] == "roc":
            assert row["fa"] == row["impostors"] // row["denom"]
    with pytest.raises(ValueError):
        fit(data.z[:101])
    with pytest.raises(ValueError):
        run({"demo": data[:473]})
