import csv
from itertools import permutations
from pathlib import Path

import numpy as np
import pytest
import torch
from face.reviews.teacher_study.analysis.benchmark import cutoff
from face.reviews.teacher_study.analysis.caps import quota_decisions
from face.reviews.teacher_study.analysis.cfp import Panel, kernels, scores, unit, views
from face.reviews.teacher_study.analysis.geometry import paired_ci, repeat, residuals
from face.reviews.teacher_study.analysis.intervals import estimate, thresholds
from face.reviews.teacher_study.analysis.reallocation import by_group
from face.reviews.teacher_study.analysis.rectangle import rectangular_ranks
from face.reviews.teacher_study.analysis.teacher_probe import audit_batch, margin
from face.reviews.teacher_study.analysis.transfer import fit_heads, matrices
from face.reviews.teacher_study.analysis.witness import fit_directions, project
from numpy.testing import assert_allclose


def fake(n=8, seed=49):
    rng = np.random.default_rng(seed)
    return Panel(unit(rng.normal(size=(n, 14, 16))), rng.uniform(-75, 75, size=(n, 14)))


def test_views_have_no_probe_in_enrollment():
    x = np.arange(14)[None, :, None]
    for role in ("frontal", "profile"):
        a, b, q = views(x, role)
        for i in range(4):
            assert len(set(q[i].ravel())) == 3
            assert not np.isin(q[i], [a[i], b[i]]).any()


def test_kernels():
    k = kernels()
    assert_allclose(k["heat"], k["heat"].T, atol=1e-13)
    assert_allclose(k["heat"].sum(0), 1.0)
    assert_allclose(np.linalg.eigvalsh(k["heat"]), np.linalg.eigvalsh(k["shuffled"]))
    assert not np.allclose(k["heat"], k["shuffled"])


def test_template_identities():
    data = fake()
    values, c = scores(fake(seed=88), data, "profile")
    a, b, q = views(data.z, "profile")
    cos = q @ unit(a + b)[:, None].swapaxes(-1, -2)
    d = q @ unit(a - b)[:, None].swapaxes(-1, -2)
    assert_allclose(values["M"], cos, atol=1e-13)
    assert_allclose(values["F"], cos - 0.1 * c[:, None, None, :] + d * d, atol=1e-13)
    assert_allclose(values["F"] - values["S"], d * d, atol=1e-13)
    dist = (
        q[:, :, :, None, :]
        - (a + b)[:, None, None, :, :] / 2
        - d[..., None] * unit(a - b)[:, None, None, :, :]
    )
    assert_allclose(values["line"], -(dist**2).sum(-1), atol=1e-13)


@pytest.mark.parametrize("den", [2, 4, 6, 7])
def test_rank_and_quota(den):
    for perm in permutations(range(6)):
        z = np.array(perm).reshape(2, 3)
        k = 6 // den
        hits = {r: 0 for r in ("rect", "intersect", "refill", "cap_only")}
        for i, j in np.ndindex(z.shape):
            a = np.roll(z, (-1 - i, -1 - j), axis=(0, 1))
            args = (a[:-1, :-1], a[-1:, :-1], a[:-1, -1:], a[-1:, -1:])
            g, q, e = rectangular_ranks(*args)
            assert g.item() == (z >= z[i, j]).sum()
            assert q.item() == (z[i] >= z[i, j]).sum()
            assert e.item() == (z[:, j] >= z[i, j]).sum()
            res = quota_decisions(*args, den)
            for key, v in res.items():
                hits[key] += int(v.item())
            assert res["refill"].item() == bool(
                z[i, j] == z[:, j].max() and (z.max(0) >= z[i, j]).sum() <= k
            )
        assert hits["refill"] == hits["rect"] == k
        assert hits["intersect"] <= k
        assert hits["cap_only"] == 3


def test_ties_and_rejection():
    z = np.ones((3, 3))
    assert not (z > cutoff(z, 2)).any()
    assert not any(
        v.item()
        for v in quota_decisions(z[:2, :2], z[2:, :2], z[:2, 2:], z[2:, 2:], 2).values()
    )
    with pytest.raises(ValueError):
        rectangular_ranks(z, z, z, z * np.nan)


def test_bootstrap_matches_explicit_owners():
    n = 5
    a = np.random.default_rng(9).integers(0, 19, (4, n, n)).astype(float)
    idx = np.array([0, 2, 2, 3, 3])
    w = np.bincount(idx, minlength=n)[None]
    groups = np.arange(20).reshape(4, 5) % 2 == 1
    true = np.diagonal(a, axis1=1, axis2=2)[:, idx]
    valid = np.broadcast_to(idx[:, None] != idx, a.shape)
    controls = a[:, idx][:, :, idx][valid]
    flags = np.broadcast_to(groups[:, None, idx], a.shape)[valid]
    t = np.sort(controls)[::-1][len(controls) // 7]
    assert thresholds(a, w, 7)[0] == t
    assert_allclose(
        estimate(a, w, np.array([t]))[0], [(true > t).mean(), (controls > t).mean()]
    )
    accepted = controls > t
    assert_allclose(
        by_group(a, w, np.array([t]), groups)[0],
        [
            accepted[flags].mean() * 1e6,
            accepted[~flags].mean() * 1e6,
            flags[accepted].mean() * 100,
        ],
    )


def test_transport():
    z = fake().z
    pole = z[0, 0]
    q = residuals(z[:, 1], z[:, 2], pole)
    assert_allclose(np.linalg.norm(q, axis=1), 1.0)
    assert_allclose(q @ pole, 0.0, atol=1e-12)
    with pytest.raises(ValueError):
        residuals(z[0, 1], pole, -pole)
    own, other = repeat(q, q)
    assert_allclose(paired_ci(q, q, np.ones((1, len(q)))), own - other)


def test_teacher_identity_and_control():
    p = {"cnn": fake(), "vit": fake(seed=19)}
    rows = audit_batch(p, "cnn", list(range(8)), np.arange(64), True)
    assert_allclose(
        rows["self"]["loss"] * 10, rows["A5v2"]["loss"] - rows["A3"]["loss"]
    )
    assert_allclose(rows["cross"]["slope"], rows["cross_swap"]["slope"])
    for r in rows.values():
        assert_allclose(r["slope"], r["genuine"] - r["nearest"], atol=1e-13)
        assert r["slope"] <= rows["oracle"]["slope"] + 1e-12


def test_projected_direction_and_derivative():
    data = torch.tensor(fake().z)
    z, a, d = fit_directions(data[:, :10], data[:, 10:12], data[0, 1])
    p = project(d["profile2"], a)
    assert_allclose((a * p).sum(), 0.0, atol=1e-12)
    assert_allclose((p * z).sum(1), 0.0, atol=1e-12)
    q = data[:, 12]
    pos = torch.arange(8).repeat_interleave(8)
    neg = (z @ q.T).masked_fill(pos[:, None] == torch.arange(8), -torch.inf).argmax(1)
    expected = (p * (q[pos] - q[neg])).sum(1).mean()
    h = 1e-6
    empirical = (margin(z + h * p, q, 8, 8) - margin(z - h * p, q, 8, 8)) / (2 * h)
    assert_allclose(expected, empirical, atol=1e-9)


def test_ridge_and_extra_split():
    h = fit_heads(fake().z)
    x = fake(seed=34).z
    b = dict(matrices(x, h))
    assert_allclose(b["linear"]["baseline"][:, [2, 3, 0, 1]], b["extra"]["baseline"])
    expected = x[:, 13] @ unit(x[:, 1] + x[:, 10] + x[:, 11]).T
    assert_allclose(b["extra"]["add_profile"][1, 1], expected)
    assert_allclose(h["profile"][1] - h["front"][1], h["difference"][1], atol=1e-13)


def test_counts_are_consistent():
    root = Path(__file__).resolve().parents[1] / "results" / "v1"

    def read(file):
        with (root / file).open() as f:
            return list(csv.DictReader(f))

    groups = read("risk.csv")
    points = read("scores.csv")
    assert len(groups) == 640 and len(points) == 256
    for a in points:
        assert int(a["tp"]) <= int(a["genuine"]) == 2040
        assert_allclose(float(a["far"]), int(a["fa"]) / 344760)
        if a["denom"] == "10000":
            g = [
                r
                for r in groups
                if all(r[k] == a[k] for k in ("encoder", "probe", "method", "rule"))
            ]
            assert len(g) == 5
            for k in ("genuine", "impostors", "tp", "fa"):
                assert sum(int(r[k]) for r in g) == int(a[k])
