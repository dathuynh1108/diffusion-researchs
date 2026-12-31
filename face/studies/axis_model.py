"""An order-invariant two-view score and a reproducible development-only logistic fit."""

from dataclasses import dataclass

import numpy as np
import torch

from .local_model import enroll
from .motion_templates import donors
from .pose_templates import unit
from .score import require


@dataclass
class Gallery:
    center: np.ndarray
    axis: np.ndarray
    similarity: np.ndarray
    photos: np.ndarray
    queries: np.ndarray
    all_mean: np.ndarray
    nuisance: np.ndarray


def gallery(x, geometry, kind="extent"):
    """Only the first eight photos determine enrollment and eligibility."""
    g = geometry[:, 0]
    ok = g[..., 0] >= 0.5
    magnitude = abs(g[..., 1])
    keep = np.where(ok, magnitude, np.inf).min(1) < np.where(ok, magnitude, -np.inf).max(1)
    i = np.flatnonzero(keep)
    ix = enroll(g[keep])[kind]
    a, b = unit(x[i[:, None], 0, ix].astype(float)).transpose(1, 0, 2)
    c = (a * b).sum(1)
    cov = np.column_stack((g[i[:, None], ix].reshape(len(i), 4), c))
    return Gallery(
        unit(a + b),
        unit(a - b),
        c,
        np.stack((a, b), axis=1),
        unit(x[i, 1].astype(float)).transpose(1, 0, 2),
        unit(unit(x[i, 0].astype(float)).mean(1)),
        cov,
    )


def reassign(g):
    """Match donors on enrollment pose, detector scores and within-pair similarity."""
    other = g.axis[donors(g.nuisance)]
    return unit(other - (other * g.center).sum(1, keepdims=True) * g.center)


def arc(mean, delta, cosine):
    # Directions in the two-dimensional center/contrast plane, at ± half-angle.
    a = ((1 + cosine) / 2).clamp(min=0).sqrt()
    b = ((1 - cosine) / 2).clamp(min=0).sqrt()
    endpoint = mean * a + delta.abs() * b
    inside = delta.abs() * a <= mean * b
    return endpoint, torch.where(inside, torch.hypot(mean, delta).clamp(max=1.0), endpoint)


def scores(g, device="cpu", full=True):
    """Yield one matrix per probe position and method to avoid a dense score cube."""

    def tensor(a):
        return torch.as_tensor(a, device=device, dtype=torch.float64)

    center, axis, similarity = map(tensor, (g.center, g.axis, g.similarity))
    if full:
        other, pooled = map(tensor, (reassign(g), g.all_mean))
    for x in g.queries:
        q = tensor(x)
        m = q @ center.T
        d = q @ axis.T
        adj = m - 0.1 * similarity
        yield "mean", m.cpu().numpy()
        yield "spread", adj.cpu().numpy()
        yield "full", (adj + d.square()).cpu().numpy()
        if full:
            yield "direction", (m + d.square()).cpu().numpy()
            yield "donor", (adj + (q @ other.T).square()).cpu().numpy()
            best, short = arc(m, d, similarity)
            yield "best", best.cpu().numpy()
            yield "arc", short.cpu().numpy()
            yield "eight", (q @ pooled.T).cpu().numpy()


def design(g, device):
    """Sign-symmetric logit predictors. Diagonal positives in each query block."""

    def tensor(a):
        return torch.as_tensor(a, device=device, dtype=torch.float64)

    center, axis, c = map(tensor, (g.center, g.axis, g.similarity))
    for x in g.queries:
        q = tensor(x)
        m = q @ center.T
        yield torch.stack([torch.ones_like(m), m, (q @ axis.T).square(), c.expand_as(m)], dim=-1)


def fit_logit(g, device="cpu"):
    """Newton updates on the original all-pairs prevalence. No data-driven cutoff."""
    coef = torch.tensor([-14.0, 50.0, 0.0, 0.0], dtype=torch.float64, device=device)
    blocks = list(design(g, device))
    truth = sum(x.diagonal(dim1=0, dim2=1).sum(1) for x in blocks)
    for _ in range(25):
        gradient = -truth
        hessian = coef.new_zeros((4, 4))
        for block in blocks:
            x = block.reshape(-1, 4)
            p = torch.sigmoid(x @ coef)
            gradient += x.T @ p
            hessian += x.T @ (x * (p * (1 - p))[:, None])
        step = torch.linalg.solve(hessian, gradient)
        if float(step.abs().max()) < 1e-6:
            break
        coef = coef - step
    else:
        raise ValueError("Development fit failed to converge")
    require(float(coef[1]) > 0, "Nonpositive mean coefficient")
    return {
        "logit": coef.tolist(),
        "relative": (coef / coef[1]).tolist(),
        "labels": len(g.center),
        "queries": len(g.center) * len(g.queries),
    }
