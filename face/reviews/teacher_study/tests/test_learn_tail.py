"""No face data. Verify pairwise features, training direction and ROC protocol."""

import numpy as np
from face.reviews.teacher_study.analysis.cfp import Panel, unit
from face.reviews.teacher_study.analysis.learn_tail import (
    TailModel,
    fit_residual,
    pair_features,
    run,
)
from face.reviews.teacher_study.analysis.transfer import run as transfer
from numpy.testing import assert_allclose


def synthetic(count):
    rng = np.random.default_rng(529)
    z = unit(rng.normal(size=(count, 1, 16)) + rng.normal(size=(count, 14, 16)))
    yaw = rng.normal(0, 5, (count, 14))
    yaw[:, 10:] += rng.choice([-65.0, 65.0], size=(count, 4))
    return Panel(z, yaw)


def test_pair_feature_moments_and_independence_of_other_owners():
    data = synthetic(24)
    s, x = pair_features(data, 4)
    q, f = data.z[5, 13], data.z[1, 2]
    c = q @ f
    a, b = np.sin(np.deg2rad([data.yaw[5, 13], data.yaw[1, 2]]))
    assert_allclose(s[2, 3, 5, 1], c)
    expected = [
        np.sign(q * f).mean() - 2 * np.arcsin(c) / np.pi,
        np.abs(q * f).sum() - 2 * (np.sqrt(1 - c * c) + c * np.arcsin(c)) / np.pi,
        18 * ((q * f) ** 2).sum() - (1 + 2 * c * c),
        18 * (q**4).sum(),
        18 * (f**4).sum(),
        abs(a - b),
        a * b,
    ]
    assert_allclose(x[2, 3, 5, 1], expected, atol=1e-12)
    model = TailModel.fit(data[12:])
    batch, two = model.scores(data[:12]), model.scores(data[[5, 1]])
    for name, scores in batch.items():
        assert_allclose(scores[..., 5, 1], two[name][..., 0, 1], atol=1e-12)


def test_rare_risk_reverses_the_learned_sign():
    # This coordinate is positive only among the most confusing 1% of negatives.
    pos = np.zeros((50, 1))
    neg = -np.ones((10000, 1))
    neg[:100] = 1
    high = np.zeros(len(neg))
    high[:100] = 2
    assert fit_residual(pos, neg, np.ones(len(pos)), high, tail=False)[0] > 0
    assert fit_residual(pos, neg, np.ones(len(pos)), high, tail=True)[0] < 0


def test_original_1f_transfer_cutoffs_and_paired_counts():
    panel = {"demo": synthetic(474)}
    base = {
        (r["rule"], r["denom"]): r
        for r in transfer(panel)
        if r["case"] == "linear" and r["method"] == "baseline"
    }
    rows = run(panel)
    assert len(rows) == 20
    for row in rows:
        ref = base[row["rule"], row["denom"]]
        assert all(np.isscalar(x) for x in row.values())
        assert row["genuine"] == 2720 and row["impostors"] == 459680
        assert row["fixed"] - row["lost"] == row["tp"] - ref["tp"]
        assert 0 <= row["fa_pairs"] <= row["fa"]
        if row["rule"] == "roc":
            assert row["fa"] == row["impostors"] // row["denom"]
        if row["method"] == "baseline":
            for key in ("tp", "fa", "threshold", "fixed", "lost"):
                assert row[key] == ref[key]
