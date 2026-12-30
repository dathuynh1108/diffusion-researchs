"""CPU checks for the reweighted within-identity term of the hard teacher."""

import pytest
import torch

from face.losses import auxiliary


@pytest.fixture
def batch():
    generator = torch.Generator().manual_seed(47)
    z = torch.randn(12, 8, dtype=torch.float64, generator=generator, requires_grad=True)
    return z, torch.arange(3).repeat_interleave(4)


def test_conditional_multiplier_controls_and_gradients(batch):
    z, labels = batch
    cfg = {"steps": [1, 2, 3, 4], "weights": [0.1, 0.2, 0.3, 0.4], "epsilon": 0.4}

    def compute(mode, **options):
        loss, stats = auxiliary(z, labels, dict(mode=mode, **cfg, **options))
        return loss.detach(), torch.autograd.grad(loss, z)[0], stats

    mass, grad_mass, _ = compute("mass")
    hard, grad_hard, hard_stats = compute("align")
    assert hard > mass and not torch.allclose(grad_hard, grad_mass)
    zero, grad_zero, _ = compute("align", conditional_multiplier=0)
    torch.testing.assert_close(zero, mass)
    torch.testing.assert_close(grad_zero, grad_mass)
    one, grad_one, _ = compute("align", conditional_multiplier=1)
    assert torch.equal(one, hard)
    assert torch.equal(grad_one, grad_hard)

    amplified, grad_amplified, stats = compute("align", conditional_multiplier=10.0)
    torch.testing.assert_close(amplified, mass + 10 * (hard - mass))
    torch.testing.assert_close(grad_amplified, grad_mass + 10 * (grad_hard - grad_mass))
    assert all(not value.requires_grad for value in stats.values())
    for t in cfg["steps"]:
        conditional = stats[f"t{t}/conditional_kl"]
        torch.testing.assert_close(conditional, hard_stats[f"t{t}/conditional_kl"])
        torch.testing.assert_close(stats[f"t{t}/loss"], hard_stats[f"t{t}/loss"] + 9 * conditional)


def test_one_hop_cancels_exactly_in_float32(batch):
    z, labels = batch
    z = z.detach().float().requires_grad_()
    mass, _ = auxiliary(z, labels, {"mode": "mass", "steps": [1]})
    amplified, _ = auxiliary(
        z, labels, {"mode": "align", "steps": [1], "conditional_multiplier": 10}
    )
    assert torch.equal(mass, amplified)
    assert torch.equal(torch.autograd.grad(mass, z)[0], torch.autograd.grad(amplified, z)[0])


@pytest.mark.parametrize("value", [-1, float("nan"), float("inf"), True, None, "10"])
def test_invalid_multiplier(batch, value):
    with pytest.raises(ValueError, match="conditional_multiplier"):
        auxiliary(*batch, {"mode": "align", "conditional_multiplier": value})


@pytest.mark.parametrize(
    "mode,gamma",
    [
        ("mass", 0),
        ("supcon", 0),
        ("uniform", 0),
        ("direct", 0),
        ("align", 0.02),
    ],
)
def test_multiplier_requires_hard_teacher(batch, mode, gamma):
    with pytest.raises(ValueError, match="conditional_multiplier"):
        auxiliary(*batch, {"mode": mode, "gamma": gamma, "conditional_multiplier": 10})
