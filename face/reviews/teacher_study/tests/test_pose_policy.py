"""Synthetic checks only. No private views or evaluation results are needed."""

import numpy as np
from face.reviews.teacher_study.analysis.cfp import Panel, unit
from face.reviews.teacher_study.analysis.pose_policy import run
from face.reviews.teacher_study.analysis.transfer import run as transfer
from numpy.testing import assert_allclose


def panel(z):
    return {"fake": Panel(z, np.zeros(z.shape[:2]))}


def test_existing_baselines_and_paired_counts():
    random = np.random.default_rng(1702)
    owners = random.normal(size=(474, 1, 10))
    data = panel(unit(owners + 0.45 * random.normal(size=(474, 14, 10))))
    rows = run(data)
    assert len(rows) == 28

    def key(r):
        return r["rule"], r["denom"], r["method"]

    old = {key(r): r for r in transfer(data) if r["case"] == "extra"}
    assert len(old) == 12
    for r in rows:
        if key(r) in old:
            other = old[key(r)]
            for name in ("threshold", "tp", "fa", "avg_true", "avg_nearest", "margin"):
                assert_allclose(r[name], other[name], atol=1e-14)
        ref = old[r["rule"], r["denom"], "add_front"]
        assert r["tp"] - ref["tp"] == r["fixed"] - r["lost"]
        assert r["fa"] - ref["fa"] == r["new_fa"] - r["removed_fa"]
        assert (r["genuine"], r["impostors"]) == (2720, 459680)
        if r["rule"] == "roc":
            assert r["fa"] == 459680 // r["denom"]
            assert r["band_impostors"] == (45 if r["denom"] == 10000 else 414)


def test_local_and_pooled_factors_use_separate_owners_and_probes():
    x, y, w = np.eye(3)
    z = np.tile(x, (474, 14, 1))
    z[:, 10:14] = y
    # Training profile pairs agree. Evaluation pairs have dot product 1/2.
    z[304:, 11] = 0.5 * y + np.sqrt(0.75) * w
    z[304:, 13] = 0.5 * y - np.sqrt(0.75) * w
    rows = {r["method"]: r for r in run(panel(z)) if r["rule"] == "transfer"}
    assert_allclose(rows["shrunk"]["pooled_factor"], 1.0)
    assert_allclose(rows["shrunk"]["mean_local_factor"], 2 / 3)
    # Opposite profile half probes have average dot 3/8 with the enrolled
    # profile mean. Reusing enrollment as probes would give 3/4 instead.
    for name, factor in (("shrunk", 2 / 3), ("pooled", 1), ("weighted", 1)):
        expected = factor * 0.375 / np.sqrt(1 + factor**2 * 0.75)
        assert_allclose(rows[name]["avg_true"], expected)
        # Threshold is determined entirely by the identical calibration pairs.
        assert_allclose(rows[name]["threshold"], 1 / np.sqrt(2))


def test_cancelling_profiles_and_boundary_ties():
    x, y = np.eye(2)
    z = np.tile(x, (474, 14, 1))
    z[:, 10:14] = [y, -y, y, -y]
    for r in run(panel(z)):
        assert r["pooled_factor"] == r["mean_local_factor"] == 0
        assert r["avg_true"] == r["avg_nearest"] == r["threshold"] == 0
        assert r["tp"] == r["fa"] == 0
        assert r["delta_genuine"] is None and r["delta_impostor"] is None
