import numpy as np
import pytest

from face.studies import channel_constraint as probe
from face.studies import channel_rank
from face.studies import channel_transfer as ct


def test_constrained_matches_full_ridge_kkt_system():
    rng = np.random.default_rng(8173)
    u = rng.normal(size=(5, 3, 10, 11))
    z = np.tanh(u) + rng.normal(size=u.shape)
    B = probe.constrained(z, u)
    centers = u[:, 0].mean(1) - u[:, 0].mean((0, 1))
    np.testing.assert_allclose(centers @ B, 0, atol=1e-12)

    # The last center is redundant. Solve directly with Lagrange multipliers.
    C = centers[:-1]
    d = u.shape[-1]
    a, b = ((x - x.mean(2, keepdims=True)).reshape(-1, d) for x in (u, z))
    H = a.T @ a + (a**2).sum() / d * np.eye(d)
    system = np.block([[H, C.T], [C, np.zeros((len(C), len(C)))]])
    rhs = np.vstack((a.T @ b, np.zeros_like(C)))
    np.testing.assert_allclose(B, np.linalg.solve(system, rhs)[:d], atol=1e-12)

    # Shifting transformed views per owner cannot change the original constraint.
    shifted = u.copy()
    shifted[:, 1:] += rng.normal(size=(len(u), 2, 1, d))
    np.testing.assert_allclose(probe.constrained(z, shifted), B, atol=1e-12)


def test_between_prediction_is_distinct_from_removed_scatter():
    x = np.random.default_rng(8174).normal(size=(7, 10, 8))
    predicted = x.mean(1, keepdims=True) / 2 + np.ones_like(x)
    stats = probe._diagnostics("fei", x, predicted)
    assert stats["between_removed"] == pytest.approx(0.75)
    assert stats["predicted_between_ratio"] == pytest.approx(0.25)
    assert stats["within_removed"] == pytest.approx(0)


def test_screen_ignores_held_out_owners_and_validation_transforms(
    tmp_path, monkeypatch
):
    monkeypatch.setattr(ct, "split", lambda _: np.split(np.arange(16), [5, 11]))
    rng = np.random.default_rng(8175)
    z, u = rng.normal(size=(2, 16, 3, 10, 9))
    path = tmp_path / "quality/layers/fei-42.npz"
    path.parent.mkdir(parents=True)
    np.savez(path, z=z, u11=u)
    before = list(probe.screen(tmp_path, "fei", 42))
    for features in (z, u):
        features[11:] = np.nan
        features[5:11, 1:] = np.nan
    np.savez(path, z=z, u11=u)
    assert list(probe.screen(tmp_path, "fei", 42)) == before


def test_centered_rank_and_full_rank_constraint():
    u = np.random.default_rng(8176).normal(size=(9, 3, 10, 8)).astype(np.float32)
    square = channel_rank.spectrum(u[:8, 0])
    full = channel_rank.spectrum(u[:, 0])
    assert (square["rank"], square["nullity"]) == (7, 1)
    assert square["sigma_min"] <= square["tolerance"] < square["sigma_min_retained"]
    assert (full["rank"], full["nullity"]) == (8, 0)
    assert full["sigma_min"] > full["tolerance"]
    assert full["relative_min"] == pytest.approx(full["sigma_min"] / full["sigma_max"])
    u = u.astype(np.float64)
    assert np.linalg.norm(probe.constrained(u[:8], u[:8])) > 0
    np.testing.assert_array_equal(probe.constrained(u, u), np.zeros((8, 8)))
