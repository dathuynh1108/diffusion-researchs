import numpy as np
import pytest
import torch
from torch.nn import functional as F

from face.studies import margin_geometry as mg
from face.studies import margin_spatial as ms
from face.studies import readout


def _data():
    rng = np.random.default_rng(94)
    x = rng.normal(size=(8, 3, 10, 6, 2))
    f = rng.normal(size=(12, 6))
    y = x.reshape(8, 3, 10, 12) @ f + rng.normal(size=6)
    t = np.array([3, 0, 7, 6])
    v = np.array([2, 1, 4])
    return x, f, y, t, v


def test_gram_uses_no_heldout_center():
    x, _, y, t, v = _data()
    x[v] += 20
    block = readout.Inputs.build(x, y).block(t, v)
    allx = np.concatenate((x[t].reshape(-1, 12), x[v, 0].reshape(-1, 12)))
    allx -= x[t, 0].mean((0, 1)).ravel()
    np.testing.assert_allclose(
        ms.centered_kernel(block), allx @ allx[:120].T, atol=1e-10
    )


@pytest.mark.parametrize("method", ["fixed", "two", "reverse"])
def test_gram_matches_explicit_fc_training(method):
    x, f, y, t, v = _data()
    block = readout.Inputs.build(x, y).block(t, v)
    kernel = torch.from_numpy(ms.centered_kernel(block))
    init, centers = ms.start(block, "affine")
    margins = mg.tables(centers)[method]
    actual = {
        step: (z, info)
        for step, z, _, info in ms.train(kernel, init, centers, margins, None)
    }
    inputs = np.concatenate((x[t].reshape(-1, 12), x[v, 0].reshape(-1, 12)))
    a = torch.from_numpy(inputs - x[t, 0].mean((0, 1)).ravel())
    w = torch.tensor(f, requires_grad=True)
    labels = torch.arange(4).repeat_interleave(30)
    for i in range(max(ms.STEPS) + 1):
        projected = a @ w
        if i in actual:
            np.testing.assert_allclose(
                projected.detach().numpy(), actual[i][0], atol=1e-10
            )
        cos = F.normalize(projected[:120]) @ torch.from_numpy(centers).T
        loss = mg.loss(cos, labels, torch.tensor(margins, dtype=torch.float64))
        (g,) = torch.autograd.grad(loss, w)
        with torch.no_grad():
            w -= g * actual[0][1]["lr"]
    assert actual[1][1]["move"] == pytest.approx(ms.FIRST_MOVE)


@pytest.mark.parametrize("source", ["affine", "spatial"])
def test_perturbing_validation_cannot_change_training(source):
    x, _, y, t, v = _data()

    def fit():
        block = readout.Inputs.build(x, y).block(t, v)
        initial, c = ms.start(block, source)
        result = list(
            ms.train(
                torch.tensor(ms.centered_kernel(block)),
                initial,
                c,
                mg.tables(c)["two"],
                None,
            )
        )
        return result[-1][1], result[-1][3]

    before, metrics = fit()
    x[v] += 10
    y[v] -= 100
    after, changed = fit()
    np.testing.assert_allclose(before[:120], after[:120], atol=1e-12)
    assert not np.allclose(before[120:], after[120:])
    assert metrics == pytest.approx(changed)
