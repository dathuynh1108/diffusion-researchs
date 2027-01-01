import numpy as np
import pytest

from face.studies import camera_scores, pose_transfer
from face.studies import channel_transfer as ct
from face.studies.quality_alignment import _unit


@pytest.fixture
def xy():
    rng = np.random.default_rng(873)
    u = rng.standard_normal((16, 3, 10, 8))
    return _unit(u + rng.normal(size=u.shape)), u


@pytest.mark.parametrize(("panel", "n"), [("fei", 200), ("muct", 276)])
def test_owner_partition(panel, n):
    fit, val, check = ct.split(panel)
    assert len(fit) == len(val) == n // 4
    assert sorted(np.r_[fit, val, check]) == list(range(n))


@pytest.mark.parametrize(
    ("panel", "held", "n", "m"),
    [("muct", 0, 12, 8), ("muct", 4, 12, 8), ("fei", "ends", 16, 9)],
)
def test_held_condition(panel, held, n, m):
    keep, seen, unseen = ct.layout(panel, held)
    assert len(keep) == 8 and seen.sum() == n and unseen.sum() == m
    a, b = np.where(seen)
    assert np.isin(np.r_[a, b + 5], keep).all()
    i, j = np.where(unseen)
    assert np.all(~np.isin(i, keep) | ~np.isin(j + 5, keep))
    assert not (seen & unseen).any()


def test_regression_uses_differences_within_transform(xy):
    z, u = xy
    B = ct.regression(z, u, "channel")
    i, j = np.triu_indices(10, k=1)
    a, b = ((t[:, :, i] - t[:, :, j]).reshape(-1, 8) for t in (u, z))
    gram = a.T @ a
    np.testing.assert_allclose(
        (gram + np.eye(8) * np.trace(gram) / 8) @ B, a.T @ b, atol=1e-10
    )
    shifted = ct.regression(z + z[:, :, :1], u - u[:, :, :1], "channel")
    np.testing.assert_allclose(B, shifted, atol=1e-12)
    for name in ("global", "augmentation", "pooled", "shuffle"):
        assert np.linalg.norm(ct.regression(z, u, name) - B) > 0.001


def test_matched_is_wccn(xy):
    z, u = xy
    view = z.reshape(len(z), -1, 8)
    r = (view - view.mean(1, keepdims=True)).reshape(-1, 8)
    cov = r.T @ r
    ref = pose_transfer.head(cov / np.trace(cov), z[:, 0].mean((0, 1)), 100)
    model = ct.fit(z, u, "matched")
    np.testing.assert_allclose(model.encode(z, u, 100), ref.encode(z), atol=4e-7)
    np.testing.assert_allclose(ct.fit(z, u, "raw").encode(z, u, 0), z, atol=1e-12)


@pytest.mark.parametrize("panel,held", [("fei", "ends"), ("muct", 3)])
def test_no_lookahead(xy, monkeypatch, panel, held):
    monkeypatch.setattr(ct, "split", lambda _: np.split(np.arange(16), [5, 11]))
    z, u = xy
    first, models = ct.select(panel, {42: xy}, held, "channel")
    outside = np.setdiff1d(np.arange(10), ct.layout(panel, held)[0])
    for x in (z, u):
        x[:, :, outside] = np.nan
        x[11:] = np.nan
        x[5:, 1:] = np.nan
    replay, after = ct.select(panel, {42: xy}, held, "channel")
    assert first == replay
    np.testing.assert_array_equal(models[42].B, after[42].B)


def test_pair_order_and_cutoffs(xy):
    z = xy[0][:, 0]
    scores = ct.pairs(z, np.ones((5, 5), bool))
    np.testing.assert_allclose(
        scores, camera_scores._scores(z.reshape(len(z), 2, 5, -1)), atol=1e-12
    )
    w = camera_scores._draws(16, 16, 25, 8761, 5)[1]
    for sc in (scores, np.round(scores, 1)):
        area, cut, strict = ct.calibrate(sc)
        np.testing.assert_allclose(cut, camera_scores._calibrate(sc, w[:1])[0])
        assert strict >= cut
        r = ct.measure(sc, w, cut, strict)
        assert r[0, 0] == pytest.approx(area)
        ref = camera_scores._stratum(sc, w, np.full(len(w), strict))
        np.testing.assert_allclose(r[-2:], np.stack([ref["tar"], ref["fmr"]]))


def test_saved_model_replays_individual_image(xy, tmp_path):
    z, u = xy
    head = ct.fit(z[:10], u[:10], "channel")
    out = tmp_path / "saved.npz"
    ct.save_model(out, head, {"strength": 30, "cut": 0.13})
    with np.load(out) as data:
        a = z[-1, 0, 0] - data["mu_z"]
        b = u[-1, 0, 0] - data["mu_u"]
        single = _unit((a - b @ data["B"]) @ data["matrix"])
        assert float(data["cut"]) == 0.13
        assert np.linalg.matrix_rank(data["matrix"]) == 8
    np.testing.assert_allclose(head.encode(z, u, 30)[-1, 0, 0], single, atol=1e-12)
