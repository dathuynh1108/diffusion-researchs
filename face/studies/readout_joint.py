"""Full-batch ArcFace SGD for the centered readout and a trainable classifier.

For fixed centered maps X, the affine weight gradient is X_train.T @ g.
Multiplication by X commutes with momentum. Its output-space velocity therefore
uses K @ g with K = X @ X_train.T, including the validation rows for replay.
Only training rows enter the loss and determine the two initial learning rates.
"""

import math

import numpy as np
import torch
from torch.nn import functional as F

from . import margin_geometry, margin_spatial, readout

MOMENTUM = 0.9


@torch.enable_grad()
def _gradients(train, classifier, labels, margins):
    z = train.detach().requires_grad_()
    w = classifier.detach().requires_grad_()
    cosine = F.linear(F.normalize(z), F.normalize(w))
    loss = margin_geometry.loss(cosine, labels, margins)
    return torch.autograd.grad(loss, (z, w))


def _lr(initial, velocity, rate):
    lr = rate * torch.linalg.vector_norm(initial) / torch.linalg.vector_norm(velocity)
    if not torch.isfinite(lr) or lr <= 0:
        raise ArithmeticError("No finite nonzero first update")
    return lr.item()


def _updates(kernel, y, classifier, rate, steps, *, dual=None):
    n = len(classifier)
    rows, remainder = divmod(kernel.shape[1], n)
    if not rows or remainder:
        raise ValueError("Expected complete training rows per owner")
    labels = torch.arange(n).repeat_interleave(rows)
    train = y[: len(labels)]
    margins = y.new_full((n, n), margin_geometry.BASE)
    velocity = torch.zeros_like(y)
    class_velocity = torch.zeros_like(classifier)
    if dual is not None:
        dual_velocity = torch.zeros_like(train)
    for step in range(1, steps + 1):
        g, h = _gradients(train, classifier, labels, margins)
        if dual is not None:
            dual_velocity.mul_(MOMENTUM).add_(g)
        velocity.addmm_(kernel, g, beta=MOMENTUM)
        class_velocity.mul_(MOMENTUM).add_(h)
        if step == 1:
            lr = _lr(train, velocity[: len(train)], rate)
            class_lr = _lr(classifier, class_velocity, rate)
        if dual is not None:
            dual.add_(dual_velocity, alpha=-lr)
        y.add_(velocity, alpha=-lr)
        classifier.add_(class_velocity, alpha=-class_lr)
        if not torch.isfinite(train).all() or not torch.isfinite(classifier).all():
            raise ArithmeticError("Nonfinite joint ArcFace update")
        yield step


def _replay(block, rate, steps, source, dual=None):
    steps = frozenset(steps)
    if not steps or any(not isinstance(s, (int, np.integer)) or s < 0 for s in steps):
        raise ValueError("Expected nonnegative integer steps")
    if not math.isfinite(rate) or rate <= 0:
        raise ValueError("Expected a positive finite first movement rate")
    initial, centers = margin_spatial.start(block, source)
    y = torch.tensor(initial, dtype=torch.float64)
    classifier = torch.tensor(centers, dtype=torch.float64)
    if 0 in steps:
        yield 0, y
    kernel = torch.as_tensor(margin_spatial.centered_kernel(block), dtype=y.dtype)
    for step in _updates(kernel, y, classifier, rate, max(steps), dual=dual):
        if step in steps:
            yield step, y


def trajectory(block: readout.Block, rate, steps=(1, 4, 16, 32), source="affine"):
    """Yield requested independent copies of the unnormalized readout in step order."""
    for step, y in _replay(block, rate, steps, source):
        yield step, y.numpy().copy()


def parameter_delta(block: readout.Block, maps_fit, rate, step, source="affine"):
    """Additive FC weight update from the selected source, excluding its initial fit.

    Maps follow the block's training owner order, then transform, view, channel,
    position. The result multiplies centered, flattened maps on the right.
    """
    width = block.y.shape[1]
    if maps_fit.ndim != 5 or maps_fit.shape[:-1] != (
        block.owners,
        3,
        block.views,
        width,
    ):
        raise ValueError("Expected the training maps in block order")
    dual = torch.zeros((block.fit_size, width), dtype=torch.float64)
    next(_replay(block, rate, (step,), source, dual))
    x = maps_fit.reshape(block.fit_size, -1).astype(np.float64)
    x -= maps_fit[:, 0].mean((0, 1), dtype=np.float64).ravel()
    return x.T @ dual.numpy()
