import numpy as np
import pytest

from face.studies import channel_transfer as ct
from face.studies import readout as ro
from face.studies import readout_dev as dev
from face.studies.quality_alignment import _unit


@pytest.mark.parametrize("method", ro.MAP_SHARE)
def test_dual_matches_primal_and_can_fold(method):
    rng = np.random.default_rng(41)
    x = rng.normal(size=(18, 4, 3))
    u = x.mean(2)
    a = x.reshape(18, -1)
    f = rng.normal(size=(12, 4))
    y = a @ f + 0.3
    space, pool = a @ a.T, u @ u.T
    head = ro.fit(space[:12, :12], pool[:12, :12], y[:12], method, views=3)
    h = np.eye(12) - np.kron(np.eye(4), np.ones((3, 3)) / 3)
    g = np.eye(12) - np.ones((12, 12)) / 12
    left = g if method in ("global", "target") else h
    right = g if method == "global" else h
    mix = ro.MAP_SHARE[method]
    s = np.sqrt(12 * mix / np.linalg.norm(h @ a[:12]) ** 2)
    t = np.sqrt(12 * (1 - mix) / np.linalg.norm(h @ u[:12]) ** 2)
    features = np.c_[s * a, t * u]
    train = left @ features[:12]
    correction = np.linalg.solve(
        train.T @ train + ro.RIDGE * np.eye(16), train.T @ right @ y[:12]
    )
    actual = head.predict(space[:, :12], pool[:, :12])
    np.testing.assert_allclose(actual, features @ correction, atol=1e-12)
    np.testing.assert_allclose(
        y - actual, a @ (f - head.update(x[:12])) + 0.3, atol=1e-12
    )


def _example():
    rng = np.random.default_rng(74)
    x = rng.normal(size=(8, 3, 10, 5, 2))
    y = x.reshape(8, 3, 10, -1) @ rng.normal(size=(10, 5)) + np.arange(5)
    return x, y, np.array([5, 3, 6, 0]), np.array([4, 7, 2])


@pytest.mark.parametrize("method", ro.METHODS)
def test_validation_cannot_affect_fit(method):
    x, y, train, val = _example()
    block = ro.Inputs.build(x, y).block(train, val)
    old, values, old_delta = block.adapt(method)
    x[val] += 1.1
    y[val] -= 0.7
    new, changed, new_delta = ro.Inputs.build(x, y).block(train, val).adapt(method)
    np.testing.assert_array_equal(old.mu_z, new.mu_z)
    np.testing.assert_array_equal(old.matrix(10), new.matrix(10))
    if old_delta is not None:
        np.testing.assert_array_equal(old_delta.dual, new_delta.dual)
    assert values.shape == changed.shape == (len(val), 10, 5)
    assert not np.allclose(values, changed)


@pytest.mark.parametrize("method", ct.PRIMARY)
def test_reproduces_existing_baselines(method):
    x, y, train, val = _example()
    z, u = _unit(y), x.mean(-1)
    model, res, _ = ro.Inputs.build(x, y).block(train, val).adapt(method)
    expected = ct.fit(z[train], u[train], method).encode(z[val, 0], u[val, 0], 10)
    np.testing.assert_allclose(_unit(res @ model.matrix(10)), expected, atol=1e-12)


def test_single_new_fc_matches_transform_on_validation():
    x, y, train, val = _example()
    block = ro.Inputs.build(x, y).block(train, val)
    model, res, delta = block.adapt("mixed")
    weight = np.linalg.lstsq(
        x.reshape(-1, 10), (y - np.arange(5)).reshape(-1, 5), rcond=None
    )[0]
    absolute = (weight - delta.update(x[train])) @ model.matrix(10)
    bias = (np.arange(5) - model.mu_z) @ model.matrix(10)
    got = x[val, 0].reshape(len(val), 10, 10) @ absolute + bias
    np.testing.assert_allclose(got, res @ model.matrix(10), atol=1e-12)


def test_reject_ambiguous_rows_and_variation():
    x, y, train, val = _example()
    data = ro.Inputs.build(x, y)
    for bad in (np.r_[train, train[0]], np.r_[train, val[0]], np.r_[train, -1]):
        with pytest.raises(ValueError):
            data.block(bad, val)
    with pytest.raises(ValueError, match="variance"):
        ro.fit(np.ones((10, 10)), np.eye(10), np.ones((10, 2)), "mixed")
    with pytest.raises(ValueError, match="view blocks"):
        ro.fit(np.eye(11), np.eye(11), np.ones((11, 2)), "mixed")


def test_wccn_selection_ties_and_incomplete():
    rows = [
        {"strength": s, "log_tar": 1.0} for _ in dev.image_train.SEEDS for s in ct.GRID
    ]
    assert dev.select(rows) == min(ct.GRID)
    rows[-1]["log_tar"] = 2.0
    assert dev.select(rows) == max(ct.GRID)
    with pytest.raises(ValueError):
        dev.select(rows[:-1])
