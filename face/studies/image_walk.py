"""Training-only positive walks. Each consecutive block of k rows is one owner."""

import math

import torch
from torch import Tensor
from torch.nn import functional as F


def _validate(x: Tensor, k: int, temperature: float) -> None:
    # Metadata only. Do not inspect device values or synchronize the training loop.
    if type(k) is not int or k < 2:
        raise ValueError("Expected at least two images per owner")
    if x.ndim != 2 or not x.numel() or len(x) % k:
        raise ValueError("Expected nonempty [owners * k, features] blocks")
    if (
        type(temperature) not in (float, int)
        or not 4 / torch.finfo(torch.float32).max < temperature < math.inf
    ):
        raise ValueError("Expected a positive, finite, representable temperature")


def _logits(z: Tensor, temperature: float) -> Tensor:
    return ((z @ z.transpose(-1, -2)).clamp(-1, 1) - 1) / temperature


@torch.no_grad()
def _teacher(logits: Tensor, variant: str) -> Tensor:
    owners, k, _ = logits.shape
    eye = torch.eye(k, device=logits.device, dtype=torch.bool)
    uniform = (~eye).float() / (k - 1)
    if variant == "uniform":
        return uniform.expand(owners, -1, -1)

    logits = logits.masked_fill(eye, -torch.inf)
    one = logits.softmax(-1)
    if variant in ("move", "cut"):
        two = one @ one
        powers = (two, two @ one, two @ two)
        if variant == "move":
            mean = sum(powers) / 3
            return (
                mean.masked_fill(eye, 0)
                + mean.diagonal(dim1=-2, dim2=-1).unsqueeze(-1) * uniform
            )

        # Cut and normalize at each depth, before averaging the targets.
        total = torch.zeros_like(one)
        for walk in powers:
            outside = walk.masked_fill(eye, 0)
            mass = outside.sum(-1, keepdim=True)
            empty = mass == 0
            total += torch.where(empty, uniform, outside / mass.masked_fill(empty, 1))
        return total / 3

    if variant not in ("nb", "hard", "degree", "mix_joint", "mix_control"):
        raise ValueError(f"Unknown image walk variant: {variant}")
    if k < 3:
        raise ValueError(
            "Nonbacktracking walks require at least three images per owner"
        )

    # Uniform second hop excludes both the anchor and the intermediate image.
    hard = (1 - one).masked_fill(eye, 0) / (k - 2)
    if variant == "hard":
        return hard

    # B[owner, i, j, l] is the transition j -> l after i -> j. Exclude i
    # before softmax to avoid a division by 1 - P[j,i] rounded to zero.
    second = logits[:, None].masked_fill(eye[:, None, :], -torch.inf).softmax(-1)
    if variant in ("nb", "mix_joint"):
        joint = (one[..., None] * second).sum(-2)
        return joint if variant == "nb" else (joint + uniform) / 2
    degree = (uniform[..., None] * second).sum(-2)
    return degree if variant == "degree" else (hard + degree) / 2


@torch.no_grad()
def targets(z: Tensor, k: int, variant: str, temperature: float = 0.125) -> Tensor:
    """Detached FP32 [owners, k, k] targets from unit-normalized input rows."""
    _validate(z, k, temperature)
    with torch.autocast(device_type=z.device.type, enabled=False):
        blocks = z.float().reshape(-1, k, z.shape[-1])
        return _teacher(_logits(blocks, temperature), variant)


def student_loss(
    raw: Tensor, k: int, variant: str, temperature: float = 0.125
) -> Tensor:
    """Mean cross entropy against a detached walk, with all nonself competitors."""
    _validate(raw, k, temperature)
    with torch.autocast(device_type=raw.device.type, enabled=False):
        z = F.normalize(raw.float(), dim=-1)
        scores = _logits(z, temperature)
        scores.fill_diagonal_(-torch.inf)
        owners = len(raw) // k

        def within_owner(matrix: Tensor) -> Tensor:
            blocks = matrix.view(owners, k, owners, k)
            return blocks.diagonal(dim1=0, dim2=2).movedim(-1, 0)

        target = _teacher(within_owner(scores.detach()), variant)
        logp = within_owner(scores.log_softmax(-1))
        # The forbidden self log-probabilities are -inf, so omit them explicitly.
        eye = torch.eye(k, device=z.device, dtype=torch.bool)
        return -(target * logp.masked_fill(eye, 0)).sum(-1).mean()
