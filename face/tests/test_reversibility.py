import numpy as np
import pytest
import torch

from face.losses import auxiliary
from face.studies.reversibility import (
    distributions,
    edge_gradient,
    imbalance,
    kl,
    project,
    recipe,
    transpose,
)


def test_projection_reproduces_pair_totals_and_stationary_flow():
    rng = np.random.default_rng(107)
    target = rng.uniform(size=(5, 8, 8)) * (1 - np.eye(8))
    target /= target.sum(axis=-1, keepdims=True)
    fitted, pi = project(target)
    flow = pi[:, :, None] * fitted
    np.testing.assert_allclose(fitted.sum(-1), 1, rtol=0, atol=1e-13)
    np.testing.assert_allclose(flow, transpose(flow), atol=1e-15)
    np.testing.assert_allclose(fitted + transpose(fitted), target + transpose(target))
    assert kl(target, fitted).mean() > 0
    with pytest.raises(ValueError):
        project(target * 0.9)


def test_only_mixture_after_conditioning_breaks_reversibility():
    views = np.random.default_rng(108).normal(size=(2, 8, 9))
    teacher, controls = distributions(views, recipe())
    assert np.all(imbalance(teacher) > 1e-6)
    fit, _ = project(teacher)
    for control in controls.values():
        assert np.max(imbalance(control)) < 1e-12
        np.testing.assert_allclose(project(control)[0], control, atol=1e-12)
        # Pythagorean equality for any reversible control under equal row weights.
        np.testing.assert_allclose(
            kl(teacher, control).mean(),
            kl(teacher, fit).mean() + kl(fit, control).mean(),
            atol=1e-12,
        )
    direct = controls["direct"]
    np.testing.assert_allclose(
        edge_gradient(direct, teacher), edge_gradient(direct, fit), atol=1e-14
    )


def test_reconstructed_kl_matches_real_auxiliary_including_negative_mass():
    views = np.random.default_rng(109).normal(size=(3, 8, 16))
    cfg = recipe()
    teacher, controls = distributions(views, cfg)
    x = torch.from_numpy(views.reshape(24, 16))
    labels = torch.arange(3).repeat_interleave(8)
    actual, _ = auxiliary(x, labels, cfg)
    unit = torch.nn.functional.normalize(x)
    prob = (8 * (unit @ unit.T)).fill_diagonal_(-torch.inf).softmax(1)
    mass_loss = -(prob * (labels[:, None] == labels)).sum(1).log().mean()
    disagreement = sum(kl(controls[f"step{t}"], teacher).mean() / 3 for t in (2, 3, 4))
    expected = mass_loss.item() + disagreement + kl(teacher, controls["direct"]).mean()
    np.testing.assert_allclose(actual.item(), expected, atol=1e-12, rtol=0)
