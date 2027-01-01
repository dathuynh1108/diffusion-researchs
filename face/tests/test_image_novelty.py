import numpy as np
import pytest
import torch

from face.studies import image_novelty as study


def test_fp64_probe_is_invariant_to_relabeling_and_order():
    rng = np.random.default_rng(10)
    z = rng.normal(size=(5, 4, 13))
    z /= np.linalg.norm(z, axis=-1, keepdims=True)
    first, values = study.probe(z)
    second, reordered = study.probe(z[::-1, ::-1].copy())
    assert second == pytest.approx(first)
    np.testing.assert_allclose(reordered, values[::-1], atol=1e-14)
    assert first["kl4"] == pytest.approx(values.mean())
    assert first["full"] > first["cond10"] > 0
    metrics, means = study.summarize(np.stack([z, z]))
    assert metrics["conditional_fraction"] == pytest.approx(
        first["cond10"] / first["full"]
    )
    np.testing.assert_allclose(means, [first["kl4"]] * 2)


def test_identical_views_remove_conditional_signal():
    x = np.repeat(np.eye(6)[:, None, :], 8, axis=1)
    metrics, _ = study.probe(x)
    assert abs(metrics["kl4"]) < 1e-14
    assert metrics["grad_relative"] < 1e-10
    assert metrics["m4"] < metrics["p"] < 1


def test_normalized_input_order_and_units(monkeypatch):
    monkeypatch.setattr(study, "BATCHES", 2)
    pixels = np.zeros((32, 8, 112, 112, 3), np.uint8)
    pixels[16:] = 255

    def model(batch):
        return torch.nn.functional.normalize(batch[:, :1, 0, 0].expand(-1, 512), dim=1)

    result = study.encode(model, pixels, "cpu")
    assert result.shape == (2, 16, 8, 512)
    assert np.all(result[0] < 0) and np.all(result[1] > 0)
    with pytest.raises(ValueError, match="unit"):
        study.encode(lambda x: torch.zeros((len(x), 512)), pixels, "cpu")
    with pytest.raises(ValueError, match="cohort"):
        study.encode(model, pixels[:-1], "cpu")
