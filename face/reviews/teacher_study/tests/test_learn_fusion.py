"""All owners, angles and descriptors are synthetic."""

import numpy as np
from face.reviews.teacher_study.analysis.cfp import Panel, unit
from face.reviews.teacher_study.analysis.learn_fusion import (
    _coordinates,
    _differences,
    _fit,
    run,
)
from face.reviews.teacher_study.analysis.pose_policy import run as policy
from numpy.testing import assert_allclose


def sample(n, seed=146):
    rng = np.random.default_rng(seed)
    z = rng.normal(size=(n, 1, 15)) + 0.7 * rng.normal(size=(n, 14, 15))
    return Panel(unit(z), rng.uniform(-90, 90, size=(n, 14)))


def test_protocol_matches_existing_and_paired_counts():
    data = {"fake": sample(474)}
    rows = run(data)
    assert len(rows) == 44

    def key(r):
        return r["rule"], r["denom"], r["method"]

    lookup = {key(r): r for r in rows}
    old = {key(r): r for r in policy(data)}
    assert len(set(lookup) & set(old)) == 12
    for r in rows:
        if key(r) in old:
            for label in ("tp", "fa", "fixed", "lost", "threshold"):
                assert_allclose(r[label], old[key(r)][label], atol=1e-13)
        assert (r["genuine"], r["impostors"]) == (2720, 459680)
        if r["rule"] == "roc":
            assert r["fa"] == 459680 // r["denom"]
        control = lookup[r["rule"], r["denom"], "learn_yaw_front"]
        assert r["tp"] - control["tp"] == (
            r["gain_vs_learn_front"] - r["loss_vs_learn_front"]
        )
        assert r["fa"] - control["fa"] == (
            r["new_fa_vs_learn_front"] - r["removed_fa_vs_learn_front"]
        )

    # Editing test samples must not change learned weights or transferred cutoffs.
    data["fake"].z[304:] = sample(170, seed=295).z
    data["fake"].yaw[304:] *= -1
    for changed in run(data):
        original = lookup[key(changed)]
        if changed["rule"] == "transfer":
            assert changed["threshold"] == original["threshold"]
        for name in changed:
            if name.startswith("coef_"):
                assert changed[name] == original[name]


def test_score_symmetries_probe_separation_and_angle_ablation():
    data = sample(9)
    simple, modes = _coordinates(data, "profile")
    original = modes["learn_yaw"]
    # 10 and 11 enroll, 12 and 13 probe the first half. Swap 10 and 11.
    swapped = np.arange(14)
    swapped[[10, 11]] = [11, 10]
    moved = Panel(data.z[:, swapped], data.yaw[:, swapped])
    _, other = _coordinates(moved, "profile")
    for k, v in original.items():
        assert_allclose(v[:, :2], other["learn_yaw"][k][:, :2], atol=1e-13)
        assert_allclose(v[:, [3, 2]], other["learn_yaw"][k][:, 2:], atol=1e-13)
    q = data.z[:, 12]
    g = unit(data.z[:, 0] + data.z[:, 10] + data.z[:, 11])
    assert_allclose(simple["add_profile"][0, 0], q @ g.T, atol=1e-13)

    data.yaw[:, 12] *= -1
    _, edited = _coordinates(data, "profile")
    for mode in ("learn", "learn_abs"):
        for k in modes[mode]:
            assert_allclose(modes[mode][k], edited[mode][k])
    assert not np.allclose(original["yaw_pool"], edited["learn_yaw"]["yaw_pool"])


def test_loss_gradient_and_hard_negative_orientation():
    _, modes = _coordinates(sample(100), "front")
    features = modes["learn_yaw"]
    d = _differences(features)
    assert d.shape == (9600, 8)
    s = features["centroid"][0, 0]
    assert_allclose(np.sort(d[:3, 0]), s[0, 0] - np.sort(s[0, 1:])[:-4:-1])
    assert_allclose(np.sort(d[4800:4803, 0]), s[0, 0] - np.sort(s[1:, 0])[:-4:-1])
    beta = _fit(features)
    w = np.array(list(beta.values()))
    mask = np.array([0, 1, 2, 3, 6])
    assert np.all(w[mask] >= 0)
    gradient = 0.01 * w - d.T @ (1 / (1 + np.exp(d @ w))) / len(d)
    projected = w - gradient
    projected[mask] = projected[mask].clip(min=0)
    assert_allclose(w, projected, rtol=0, atol=5e-4)


def test_tied_inputs_no_spurious_learning_or_acceptance():
    fake = Panel(np.ones((474, 14, 1)), np.zeros((474, 14)))
    for r in run({"fake": fake}):
        assert r["tp"] == r["fa"] == 0
        if r["method"].startswith("learn"):
            assert r["coef_centroid"] == 0
