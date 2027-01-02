"""Check Gram-coordinate SGD against two ordinary trainable linear layers."""

import math

import numpy as np
import pytest
import torch
from torch.nn import functional as F

from face.studies import margin_spatial, readout
from face.studies import readout_joint as joint


def _example():
    rng = np.random.default_rng(247)
    maps = rng.normal(size=(9, 3, 10, 7, 3))
    weights = rng.normal(size=(21, 7))
    y = maps.reshape(9, 3, 10, -1) @ weights + rng.normal(size=7)
    return maps, weights, y, np.array([5, 1, 2, 6, 0]), np.array([7, 4, 8])


def _arcface(features, classifier, labels):
    cosine = F.linear(F.normalize(features), F.normalize(classifier.weight))
    target = cosine.gather(1, labels[:, None])
    theta = target.acos()
    delta = torch.where(
        theta + 0.5 < math.pi, (theta + 0.5).cos(), target - 0.5 * math.sin(0.5)
    )
    logits = cosine.scatter(1, labels[:, None], delta)
    return F.cross_entropy(64 * logits, labels)


@pytest.mark.parametrize("source", ["affine", "spatial"])
@pytest.mark.parametrize("views", [4, 10])
def test_joint_sgd_matches_explicit_full_readout_and_classifier(source, views):
    x, weight, y, train, val = _example()
    x, y = x[:, :, :views], y[:, :, :views]
    block = readout.Inputs.build(x, y).block(train, val)
    if source == "spatial":
        _, _, correction = block.adapt("spatial")
        weight = weight - correction.update(x[train])
    rows = np.concatenate([x[train].reshape(-1, 21), x[val, 0].reshape(-1, 21)])
    matrix = torch.from_numpy(rows - x[train, 0].mean((0, 1)).ravel())
    m = 3 * views * len(train)
    labels = torch.arange(len(train)).repeat_interleave(3 * views)
    fc = torch.nn.Linear(21, 7, bias=False, dtype=torch.float64)
    classifier = torch.nn.Linear(7, len(train), bias=False, dtype=torch.float64)
    with torch.no_grad():
        fc.weight.copy_(torch.from_numpy(weight.T))
        initial = fc(matrix[:m])
        centers = F.normalize(
            F.normalize(initial).reshape(len(train), 3 * views, -1).mean(1)
        )
        classifier.weight.copy_(centers)
    rate = 0.013
    snapshots = dict(
        joint.trajectory(block, rate, steps=(0, 1, 2, 4, 8), source=source)
    )
    np.testing.assert_allclose(snapshots[0], fc(matrix).detach().numpy(), atol=1e-11)
    fit_maps = x[train]
    before = fit_maps.copy()
    zero = joint.parameter_delta(block, fit_maps, rate, 0, source)
    assert zero.shape == weight.shape and zero.dtype == np.float64
    np.testing.assert_array_equal(zero, np.zeros_like(weight))
    for step in range(1, 9):
        _arcface(fc(matrix[:m]), classifier, labels).backward()
        if step == 1:
            displacement = matrix[:m] @ fc.weight.grad.T
            readout_lr = rate * initial.norm() / displacement.norm()
            classifier_lr = rate * centers.norm() / classifier.weight.grad.norm()
            optimizer = torch.optim.SGD(
                [
                    {"params": fc.parameters(), "lr": readout_lr.item()},
                    {"params": classifier.parameters(), "lr": classifier_lr.item()},
                ],
                momentum=0.9,
            )
        optimizer.step()
        optimizer.zero_grad()
        if step in snapshots:
            np.testing.assert_allclose(
                snapshots[step], fc(matrix).detach().numpy(), rtol=1e-10, atol=1e-10
            )
            delta = joint.parameter_delta(block, fit_maps, rate, step, source)
            np.testing.assert_allclose(
                weight + delta, fc.weight.detach().numpy().T, rtol=1e-10, atol=1e-10
            )
            np.testing.assert_allclose(
                snapshots[0] + matrix.numpy() @ delta, snapshots[step], atol=1e-10
            )
    np.testing.assert_array_equal(fit_maps, before)


def test_dual_tracking_preserves_trajectory_and_rejects_wrong_maps():
    maps, _, output, train, val = _example()
    block = readout.Inputs.build(maps, output).block(train, val)
    for source in ("affine", "spatial"):
        dual = torch.zeros((block.fit_size, output.shape[-1]), dtype=torch.float64)
        steps = (0, 1, 4, 16)
        reference = dict(joint.trajectory(block, 0.02, steps, source))
        for step, y in joint._replay(block, 0.02, steps, source, dual):
            np.testing.assert_array_equal(y.numpy(), reference[step])
    with pytest.raises(ValueError, match="training maps"):
        joint.parameter_delta(block, maps, 0.02, 1)


@pytest.mark.parametrize("views", [4, 10])
def test_first_update_both_groups_and_variable_owner_size(views):
    maps, _, output, train, val = _example()
    block = readout.Inputs.build(maps, output).block(train, val)
    kernel = margin_spatial.centered_kernel(block)
    initial, c = margin_spatial.start(block, "affine")
    keep = np.arange(len(train) * 30).reshape(-1, 3, 10)[:, :, :views].ravel()
    y, w = torch.tensor(initial[keep]), torch.tensor(c)
    k = torch.tensor(kernel[np.ix_(keep, keep)])
    rate = 0.037
    assert list(joint._updates(k, y, w, rate, 1)) == [1]
    assert np.linalg.norm(y.numpy() - initial[keep]) / np.linalg.norm(
        initial[keep]
    ) == pytest.approx(rate)
    assert np.linalg.norm(w.numpy() - c) / np.linalg.norm(c) == pytest.approx(rate)
    with pytest.raises(ValueError, match="complete"):
        list(joint._updates(k[:, :-1], y, w, rate, 1))


def test_unseen_rows_do_not_set_either_learning_rate():
    maps, _, output, train, val = _example()

    def replay():
        block = readout.Inputs.build(maps, output).block(train, val)
        return dict(joint.trajectory(block, 0.02))

    original = replay()
    maps[val] *= 100.0
    output[val] += 100.0
    shifted = replay()
    assert list(original) == [1, 4, 16, 32]
    for step, values in original.items():
        m = len(train) * 30
        np.testing.assert_array_equal(values[:m], shifted[step][:m])
        assert not np.allclose(values[m:], shifted[step][m:])


def test_gradients_finite_even_at_aligned_and_opposite_targets():
    w = torch.eye(4, dtype=torch.float64)
    z = torch.cat((w, -w))
    labels = torch.arange(4).repeat(2)
    margins = torch.full((4, 4), 0.5, dtype=w.dtype)
    g, h = joint._gradients(z, w, labels, margins)
    assert torch.isfinite(g).all() and torch.isfinite(h).all()
    torch.testing.assert_close((h * w).sum(1), torch.zeros(4, dtype=w.dtype))


def test_zero_signal_and_invalid_schedule_rejected():
    maps, _, y, train, val = _example()
    block = readout.Inputs.build(maps, y).block(train, val)
    for rate in (0, -1, np.inf, np.nan):
        with pytest.raises(ValueError, match="rate"):
            list(joint.trajectory(block, rate))
    for steps in ((), (-1,), (0.7,)):
        with pytest.raises(ValueError, match="steps"):
            list(joint.trajectory(block, 0.01, steps))
    with pytest.raises(ArithmeticError, match="nonzero"):
        list(
            joint._updates(
                torch.zeros((60, 60)),
                torch.randn((60, 5)),
                torch.randn((2, 5)),
                0.01,
                1,
            )
        )
