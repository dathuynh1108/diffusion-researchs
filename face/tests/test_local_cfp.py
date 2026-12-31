import numpy as np
import pytest

from face.studies.local_cfp import compare, decisions, matrices, roster
from face.studies.pose_templates import unit


def test_same_probe_slots_and_no_reuse_in_pooling():
    groups = [[(np.arange(6), np.arange(6, 9)), (np.arange(9, 15), np.arange(15, 18))]]
    probes, refs, pooled, same = roster(groups, 3)
    assert not np.intersect1d(probes, np.concatenate(pooled)).size
    np.testing.assert_array_equal(same[:, :, 0], refs)
    for i, enrolled in enumerate(pooled):
        assert len(enrolled) == 7 and len(np.intersect1d(enrolled, same[i])) == 4
    with pytest.raises(ValueError, match="Repeated image"):
        roster(groups * 2, 3)


def test_closed_ridge_matches_independent_centered_linear_regression():
    rng = np.random.default_rng(891)
    q = unit(rng.normal(size=(4, 5)))
    r = unit(rng.normal(size=(4, 2, 5)))
    qmeta = np.array([[0.7, 0.3], [0.75, 0], [0.9, 1.15], [0, 0]])
    rmeta = np.array(
        [
            [[0.7, 0.1], [0.8, -0.51]],
            [[0.95, 0.1], [0.65, 1.2]],
            [[0.9, -0.23], [0.7, -0.8]],
            [[0, 0], [0.9, 0.5]],
        ]
    )
    observed = matrices(q, r, q, qmeta, rmeta, "profile")
    np.testing.assert_allclose(observed["mean"], q @ unit(r.sum(1)).T, atol=1e-14)
    np.testing.assert_allclose(observed["role_60"], q @ unit(0.4 * r[:, 0] + 0.6 * r[:, 1]).T)

    def attributes(x):
        p = np.clip(x[..., 1] / 0.30, -7 / 3, 7 / 3)
        return np.stack([p, abs(p)], axis=-1)

    for i in range(3):
        design = attributes(rmeta[i])
        x = design - design.mean(0)
        mean = r[i].mean(0)
        beta = np.linalg.solve(x.T @ x + 8 * np.eye(2), x.T @ (r[i] - mean))
        correction = (attributes(qmeta[:3]) - design.mean(0)) @ beta
        for method, change in (("ridge", correction), ("reversed", -correction)):
            expected = (q[:3] * unit(mean + change)).sum(1)
            np.testing.assert_allclose(observed[method][:3, i], expected, atol=1e-13)
    for method in ("ridge", "reversed", "magnitude", "confidence", "role_matched"):
        np.testing.assert_allclose(observed[method][3], observed["mean"][3])
        np.testing.assert_allclose(observed[method][:, 3], observed["mean"][:, 3])


def test_independent_thresholds_and_exact_roc_counts():
    m = np.random.default_rng(12).normal(size=(11, 11))
    full, cross, counts = decisions(m, 6, 10)
    assert counts["roc_fa"] == 11 and counts["cross_impostors"] == 50
    np.testing.assert_array_equal(
        full, m.diagonal() > sorted(m[~np.eye(11, dtype=bool)], reverse=True)[11]
    )
    second = m[6:, 6:]
    boundary = sorted(second[~np.eye(5, dtype=bool)], reverse=True)[2]
    np.testing.assert_array_equal(cross[:6], m.diagonal()[:6] > boundary)
    changed = m.copy()
    changed[:6, :6] += 50
    assert decisions(changed, 6, 10)[2]["threshold_test_first"] == counts["threshold_test_first"]
    rec = list(compare({"mean": m, "new": changed}, 6, 10))
    for task in ("roc", "cross"):
        assert (
            rec[1][task + "_ta"] - rec[0][task + "_ta"]
            == rec[1][task + "_fixed"] - rec[1][task + "_lost"]
        )
    with pytest.raises(ValueError, match="boundary tie"):
        decisions(np.eye(11), 6, 10)
