"""Geometry and CPU replays have independent, inspectable denominators."""

import hashlib

import numpy as np
import pytest
import torch

from face.studies import image_novelty_check as check


def test_all_class_pairs_and_population_variance():
    # Centers are 0, 2 and 6. Within variances are 1, 0 and 4.
    z = np.array([[-1, 1], [2, 2], [4, 8]], dtype=float).reshape(1, 3, 2, 1)
    result = check.geometry(z)
    assert result["within_variance"] == pytest.approx(5 / 3)
    assert result["cdnv"] == pytest.approx((1 / 8 + 5 / 72 + 4 / 32) / 3)
    with pytest.raises(ValueError):
        check.geometry(np.zeros_like(z))


def test_mirror_audit_uses_the_width_axis(monkeypatch):
    x = np.arange(112 * 112 * 3, dtype=np.uint8).reshape(112, 112, 3)
    pixels = {hashlib.sha256(x).digest()}
    monkeypatch.setattr(
        check.prepare_eval, "pilot_inventory", lambda _: (set(), pixels)
    )
    assert check.mirror_hits(x, None) == 0
    assert check.mirror_hits(x[:, ::-1], None) == 1


def test_replay_identical_vectors(monkeypatch):
    z = np.random.default_rng(2).normal(size=(2, 4, 3, 8))
    z /= np.linalg.norm(z, axis=-1, keepdims=True)
    monkeypatch.setattr(check.image_novelty, "encode", lambda *args: z)
    row = check.replay(torch.nn.Identity(), None, z)
    assert row["images"] == 24
    assert row["max_l2"] == row["max_relative_kl4_batch"] == 0
    assert row["cpu_kl4"] == row["device_kl4"]
