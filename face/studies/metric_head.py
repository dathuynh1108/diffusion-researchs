"""Fit gallery-free projections to the spread of same-identity local means."""

import numpy as np

from ..reviews.teacher_study.analysis import compact_teacher as teacher
from ..reviews.teacher_study.analysis.compact_head import CompactHead


def _gram(x):
    flat = x.reshape(-1, x.shape[-1])
    return flat.T @ flat


def _within(x):
    return _gram(x - x.mean(axis=1, keepdims=True))


def _edge_scatter(x, p):
    """Sum p_ij (x_i - x_j)(x_i - x_j)^T without materializing edge vectors."""
    degree = p.sum(1) + p.sum(2)
    laplacian_x = degree[..., None] * x - (p + p.swapaxes(1, 2)) @ x
    d = x.shape[-1]
    return x.reshape(-1, d).T @ laplacian_x.reshape(-1, d)


def _shuffle(p, rng):
    owners, views, _ = p.shape
    order = rng.permuted(np.broadcast_to(np.arange(views), (owners, views)), axis=1)
    return p[np.arange(owners)[:, None, None], order[:, :, None], order[:, None, :]]


def _unit_trace(matrix):
    trace = np.trace(matrix)
    if trace <= 0:
        raise ValueError("Expected nonzero within-identity variation")
    return matrix / trace


def _head(axes, scatter, center):
    # Keep the full-space trace normalization even after reducing to 128 axes.
    block = axes.T @ scatter @ axes
    values, basis = np.linalg.eigh((block + block.T) / 2)
    scale = (1 + 0.1 * len(center) * values) ** -0.5
    return CompactHead(axes @ ((basis * scale) @ basis.T), center)


def fit(groups, width=128):
    """Pool per-image moments across groups of equal-size identities.

    Each array has shape [identities, views, dimension]. For the DigiFace
    block control, 32 views must be interleaved in image_fit_data order.
    """
    if not groups:
        raise ValueError("Missing fitting data")
    d = groups[0].shape[-1]
    if not 1 <= width <= d:
        raise ValueError("Invalid output dimension")
    keys = ["within", "local", "shuffle", "near", "far"]
    if all(x.shape[1] == 32 for x in groups):
        keys.append("block")
    moments = {key: np.zeros((d, d)) for key in keys}
    rng = np.random.default_rng(881)
    total = np.zeros((d, d))
    center = np.zeros(d)
    count = 0
    for group in groups:
        if (
            group.ndim != 3
            or group.shape[-1] != d
            or group.shape[1] < 3
            or not len(group)
        ):
            raise ValueError("Expected at least three views of each identity")
        for start in range(0, len(group), 64):
            x = group[start : start + 64].astype(np.float64)
            norms = np.linalg.norm(x, axis=2, keepdims=True)
            if not np.allclose(norms, 1, rtol=0, atol=1e-6):
                raise ValueError("Expected unit vectors")
            x /= norms
            count += x.shape[0] * x.shape[1]
            center += x.sum((0, 1))
            total += _gram(x)
            p = next(v for k, v in teacher.walk_blocks(x) if k == "one")
            moments["within"] += _within(x)
            moments["local"] += _within(p @ x)
            moments["shuffle"] += _within(_shuffle(p, rng) @ x)
            moments["near"] += _edge_scatter(x, p)
            far = np.exp(-(x @ x.swapaxes(1, 2)) / 0.07) * (1 - np.eye(x.shape[1]))
            moments["far"] += _edge_scatter(x, far / far.sum(2, keepdims=True))
            if "block" in moments:
                moments["block"] += _within(x.reshape(len(x), 8, 4, d).mean(1))
    center /= count
    _, axes = teacher.leading(total - count * np.outer(center, center), width)
    w = _unit_trace(moments["within"])
    g = _unit_trace(moments["local"])
    mixture = (2 * w + g) / 3
    heads = {
        "graph": _head(axes, mixture, center),
        "pca": CompactHead(axes, center),
        "wccn": _head(axes, w, center),
        "local": _head(axes, g, center),
        "full": _head(np.eye(d), mixture, center),
    }
    for name in keys[2:]:
        heads[name] = _head(axes, (2 * w + _unit_trace(moments[name])) / 3, center)
    return heads
