"""Equalize one-step retention within owners while preserving both conditional walks."""

import numpy as np
import torch
from torch import Tensor

from ..graph import log_affinity, transition
from .image_bound import _kl


@torch.no_grad()
def flatten(student: Tensor, views: int) -> Tensor:
    """Reweight a dense FP64 transition matrix with contiguous owner blocks.

    In each row keep T = P(. | same) and N = P(. | different) fixed, replacing
    only their mixing weights by the arithmetic means for that row's owner.
    """
    if (
        student.ndim != 2
        or student.shape[0] != student.shape[1]
        or student.dtype != torch.float64
        or type(views) is not int
        or views < 3
        or len(student) < 2 * views
        or len(student) % views
    ):
        raise ValueError("Expected a square FP64 walk with complete owner blocks")
    labels = torch.arange(len(student), device=student.device) // views
    same = labels[:, None] == labels[None, :]
    inside = student.masked_fill(~same, 0)
    outside = student.masked_fill(same, 0)
    p = inside.sum(1, keepdim=True)
    other = outside.sum(1, keepdim=True)
    if (
        not (student >= 0).all()
        or not ((p > 0) & (other > 0)).all()
        or not ((p + other - 1).abs() <= 1e-12).all()
    ):
        raise ValueError("Each probability row must give mass to both groups")
    mean = p.reshape(-1, views).mean(1, keepdim=True).repeat_interleave(views, 0)
    return mean * (inside / p) + (1 - mean) * (outside / other)


def _blocks(matrix: Tensor, views: int) -> Tensor:
    owners = len(matrix) // views
    blocks = matrix.reshape(owners, views, owners, views)
    return blocks.diagonal(dim1=0, dim2=2).movedim(-1, 0)


def _endpoints(student: Tensor, target: Tensor) -> tuple[Tensor, Tensor, Tensor]:
    k = target.shape[-1]
    # Mask after powering for all returning paths, before powering for stay only.
    full = _blocks(torch.linalg.matrix_power(student, 4), k)
    stay = torch.linalg.matrix_power(_blocks(student, k), 4)
    mass = full.sum(-1)
    # At depth four every same-owner endpoint is reachable for k >= 3.
    kl = _kl(target, (full / mass[..., None]) / target)
    stay_kl = _kl(target, (stay / stay.sum(-1, keepdim=True)) / target)
    return kl, stay_kl, mass


@torch.no_grad()
def measure(batch: np.ndarray) -> dict[str, np.ndarray]:
    """Return FP64 [owners, views] diagnostics on the original and reweighted graph."""
    if batch.ndim != 3 or batch.dtype.kind != "f":
        raise ValueError("Expected floating embeddings [owners, views, dimension]")
    n, k, d = batch.shape
    if n < 2 or k < 3 or not d:
        raise ValueError("Need at least two owners, three views and one feature")
    z = torch.from_numpy(np.ascontiguousarray(batch, dtype=np.float64)).reshape(
        n * k, d
    )
    norms = z.norm(dim=-1)
    if not (torch.isfinite(norms) & (norms > 0)).all():
        raise ValueError("Expected finite nonzero embeddings")
    student = transition(log_affinity(z, 0.25))
    flat = flatten(student, k)
    inside = _blocks(student, k)
    p = inside.sum(-1)
    target = torch.linalg.matrix_power(inside / p[..., None], 4)
    kl, stay, mass = _endpoints(student, target)
    flat_kl, flat_stay, flat_mass = _endpoints(flat, target)
    # The stay-only block becomes p_bar^4 * T^4 for each owner.
    if not (flat_stay.abs() <= 1e-12).all():
        raise ArithmeticError("Flat stay-only walk disagrees with the teacher")
    sd = p.log().std(dim=1, correction=0, keepdim=True)
    return {
        "kl4": kl.numpy(),
        "stay": stay.numpy(),
        "m4": mass.numpy(),
        "flat_kl4": flat_kl.numpy(),
        "flat_stay": flat_stay.numpy(),
        "flat_m4": flat_mass.numpy(),
        "sd_log_p": sd.repeat(1, k).numpy(),
    }
