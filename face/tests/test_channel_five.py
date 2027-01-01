"""Matched budget, owner split and paired contrasts on synthetic features."""

import numpy as np
import pytest
import torch

from face.studies import channel_five as five
from face.studies import channel_transfer as ct
from face.studies.quality_alignment import _unit


def test_extract_transform_order_and_old_vectors(monkeypatch):
    pixels = np.zeros((2, 10, 112, 112, 3), np.uint8)
    pixels[:, :, 0, 0, 0] = 100
    pixels[:, :, 0, 2, 0] = np.arange(20).reshape(2, 10)

    def stream(model, images, device):
        codes = images[:, :, 0, 0, 0]
        return {"z": np.eye(512, dtype=np.float32)[codes], "u11": codes[..., None]}

    monkeypatch.setattr(five.transfer_features, "_stream", stream)
    monkeypatch.setattr(five.transfer_features, "_cpu_replay", lambda *_: {})
    codes = np.arange(20).reshape(2, 10)
    expected = {
        "shift": np.eye(512, dtype=np.float32)[codes],
        "brightness": np.eye(512, dtype=np.float32)[np.full((2, 10), 80)],
    }
    batch, _ = five._extract(torch.nn.Identity(), pixels, expected, "cpu")
    np.testing.assert_array_equal(batch["u11"][:, 0, :, 0], codes)
    assert np.all(batch["u11"][:, 1] == 80)
    expected["shift"] = expected["shift"][::-1]
    with pytest.raises(ValueError, match="replay"):
        five._extract(torch.nn.Identity(), pixels, expected, "cpu")


def test_support_is_five_fit_transforms_only_and_original_center():
    rng = np.random.default_rng(127)
    fit, dev, check = ct.split("muct")

    def inputs():
        base = rng.normal(size=(276, 3, 10, 8))
        extra = rng.normal(size=(69, 2, 10, 8))
        result = five._join(base, extra, fit)
        np.testing.assert_array_equal(result[fit, :3], base[fit])
        np.testing.assert_array_equal(result[fit, 3:], extra)
        assert np.isnan(result[np.r_[dev, check], 1:]).all()
        result[check] = np.nan
        return result

    z, u = inputs(), inputs()
    z[fit] = _unit(z[fit])
    z[dev, 0] = _unit(z[dev, 0])
    records, models = ct.select("muct", {42: (z, u)}, None, "channel")
    assert sum(r["selected"] for r in records) == 1
    assert np.isfinite([r["log_tar"] for r in records]).all()
    model = models[42]
    np.testing.assert_allclose(model.mu_z, z[fit, 0].mean((0, 1)))
    np.testing.assert_allclose(model.mu_u, u[fit, 0].mean((0, 1)))
    a, b = [
        (v[fit] - v[fit].mean(axis=2, keepdims=True)).reshape(-1, 8) for v in (u, z)
    ]
    gram = a.T @ a
    expected = np.linalg.solve(gram + np.trace(gram) / 8 * np.eye(8), a.T @ b)
    np.testing.assert_allclose(model.B, expected, atol=1e-13)
    residual = (z[fit] - u[fit] @ expected).reshape(69, 50, 8)
    within = (residual - residual.mean(1, keepdims=True)).reshape(-1, 8)
    scatter = within.T @ within
    np.testing.assert_allclose(
        (model.axes * model.eig) @ model.axes.T,
        8 * scatter / np.trace(scatter),
        atol=1e-13,
    )


def test_effects_reuse_draws_before_quantiles():
    rng = np.random.default_rng(34)
    base = rng.normal(size=(4, 6, 46))
    samples = {"channel_50": base, "all": base - 0.005, "channel": base + 0.003}
    a, b = five._effects(samples)
    for row, expected in ((a, 0.005), (b, -0.003)):
        assert row["positive_seeds"] == (4 if expected > 0 else 0)
        for k in ("log_tar", "log_tar_low", "log_tar_high"):
            assert row[k] == pytest.approx(expected)
