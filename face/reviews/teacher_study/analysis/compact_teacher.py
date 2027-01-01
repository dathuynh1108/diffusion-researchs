"""Fit one shared projection from train-only, within-owner random walks."""

from dataclasses import dataclass

import numpy as np


def walk_blocks(x):
    """Return transitions for a batch [owner, images, features] of unit rows."""
    size = x.shape[1]
    if size < 2:
        raise ValueError("Each training owner needs at least two images")
    eye = np.eye(size)
    uniform = (1 - eye) / (size - 1)
    weights = np.exp((x @ x.swapaxes(-1, -2) - 1) / 0.07) * (1 - eye)
    one = weights / weights.sum(-1, keepdims=True)
    two = one @ one
    mix = (one + two + two @ one + two @ two) / 4
    yield "uniform", np.broadcast_to(uniform, one.shape)
    yield "half_self", np.broadcast_to((eye + uniform) / 2, one.shape)
    yield "one", one
    for name, kernel in (("two", two), ("mix", mix)):
        mass = kernel.diagonal(axis1=-1, axis2=-2)[..., None]
        outside = kernel * (1 - eye)
        yield name, kernel
        yield name + "_move", outside + mass * uniform
        remaining = outside.sum(-1, keepdims=True)
        yield (
            name + "_cut",
            np.divide(
                outside,
                remaining,
                where=remaining > 0,
                out=np.broadcast_to(uniform, one.shape).copy(),
            ),
        )


@dataclass(frozen=True)
class Moments:
    total: np.ndarray
    graphs: dict[str, np.ndarray]
    returns: list[dict]

    @property
    def rank(self):
        return float(np.trace(self.total) ** 2 / np.sum(self.total**2))

    def strength(self, k):
        return max(0.0, 1 - k / self.rank)


def flatten(groups):
    return np.vstack([x.reshape(-1, x.shape[-1]) for x in groups])


def moments(groups):
    """Symmetrize the projected transition. Rows, not owners, have equal weight."""
    z = flatten(groups)
    graphs = {}
    returns = []
    for x in groups:
        n, m, d = x.shape
        rows = x.reshape(-1, d)
        for name, kernel in walk_blocks(x):
            cross = rows.T @ (kernel @ x).reshape(-1, d)
            graphs[name] = graphs.get(name, 0) + (cross + cross.T) / 2
            if name in ("two", "mix"):
                diag = kernel.diagonal(axis1=-1, axis2=-2)
                returns.append(
                    {
                        "method": name,
                        "shots": m,
                        "owners": n,
                        "mean_return": float(diag.mean()),
                        "full_return": int((diag == 1).sum()),
                    }
                )
    return Moments(z.T @ z, graphs, returns)


def leading(matrix, k):
    values, vectors = np.linalg.eigh((matrix + matrix.T) / 2)
    return values[::-1][:k], vectors[:, ::-1][:, :k]


def whitening(total, strength):
    """Inverse square root of trace-preserving covariance shrinkage."""
    if not 0 <= strength <= 1:
        raise ValueError("Invalid normalization strength")
    if strength == 0:
        return np.eye(len(total))
    values, vectors = np.linalg.eigh(total)
    denom = (1 - strength) * values.mean() + strength * values
    if np.min(denom) <= 0:
        raise ValueError("Need a positive definite metric")
    return (vectors / np.sqrt(denom)) @ vectors.T


def solve(matrix, scale, k):
    if not 1 <= k <= len(matrix):
        raise ValueError("Invalid projection width")
    _, vectors = leading(scale @ matrix @ scale, k)
    return scale @ vectors


def projections(fit, k):
    """The adaptive four-step head is mix_move_rank. Others are controls."""
    for label, strength in (("plain", 0.0), ("rank", fit.strength(k)), ("fixed", 0.5)):
        scale = whitening(fit.total, strength)
        for name, matrix in fit.graphs.items():
            if label == "fixed" and name not in ("uniform", "mix_move"):
                continue
            yield f"{name}_{label}", solve(matrix, scale, k), strength


def references(groups, k):
    x = flatten(groups)
    d = x.shape[1]
    zero = np.zeros(d)
    eye = np.eye(d)
    yield "raw", eye, zero
    yield "slice", eye[:, :k], zero
    rng = np.random.default_rng(2017)
    for i in range(3):
        yield f"random{i}", np.linalg.qr(rng.normal(size=(d, d)))[0][:, :k], zero
    mean = x.mean(0)
    z = x - mean
    yield "pca_origin", leading(x.T @ x, k)[1], zero
    values, axes = leading(z.T @ z, k)
    yield "pca", axes, mean
    yield "wpca", axes / np.sqrt(values.clip(min=values[0] * 1e-12)), mean
    residual = flatten([v - v.mean(1, keepdims=True) for v in groups])
    within = residual.T @ residual
    between = z.T @ z - within
    yield "centroids", leading(between, k)[1], mean
    for label, ridge in (("lda01", 0.1), ("lda1", 1.0)):
        yield label, solve(between, whitening(within, 1 / (1 + ridge)), k), mean
