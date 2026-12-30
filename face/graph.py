"""Dense Markov walks. A forbidden edge is -inf in log space, zero in P."""

import math
from collections.abc import Sequence

import torch
import torch.nn.functional as F
from torch import Tensor


def log_affinity(z: Tensor, epsilon: float, *, self_loops: bool = False) -> Tensor:
    """Log Gaussian kernel on the unit sphere, independent of labels."""
    with torch.autocast(device_type=z.device.type, enabled=False):
        z = F.normalize(z if z.dtype == torch.float64 else z.float(), dim=-1)
        if not 8 / torch.finfo(z.dtype).max < epsilon < math.inf:
            raise ValueError("epsilon must be positive, finite and representable")
        similarity = (z @ z.T).clamp(-1, 1)
        logits = -(2 - 2 * similarity).clamp_min(0) / epsilon
        if not self_loops:
            diagonal = torch.eye(len(z), device=z.device, dtype=torch.bool)
            logits = logits.masked_fill(diagonal, -torch.inf)
        return logits


def transition(log_kernel: Tensor, *, alpha: float = 0.0, lazy: bool = False) -> Tensor:
    """Row-normalize K_ij / (q_i q_j)^alpha. Isolated rows stay zero, even when lazy."""
    if not 0 <= alpha <= 1:
        raise ValueError("alpha must be in [0, 1]")
    # Avoid softmax(-inf, ..., -inf) and its undefined backward on isolated rows.
    active = (log_kernel != -torch.inf).any(dim=1)
    logits = log_kernel.masked_fill(~active[:, None], 0)
    if alpha:
        # The row factor q_i^-alpha cancels in the final normalization.
        log_q = torch.logsumexp(logits, dim=1)
        logits = logits - alpha * log_q[None, :]
    prob = logits.softmax(dim=1).masked_fill(~active[:, None], 0)
    if lazy:
        prob = (prob + torch.diag(active.to(prob.dtype))) * 0.5
    return prob


@torch.no_grad()
def teacher_transition(
    log_kernel: Tensor,
    same: Tensor,
    *,
    gamma: float = 0.0,
    uniform: bool = False,
    alpha: float = 0.0,
    lazy: bool = False,
) -> Tensor:
    """Apply identity weights before recomputing degrees. No encoder gradient."""
    if not 0 <= gamma <= 1:
        raise ValueError("gamma must be in [0, 1]")
    if uniform:
        # A4 discards all geometry except the shared diagonal policy.
        log_kernel = log_kernel.masked_fill(log_kernel.isfinite(), 0)
        gamma = 0.0
    if gamma == 0:
        guided = log_kernel.masked_fill(~same, -torch.inf)
    else:
        guided = log_kernel + (~same).to(log_kernel.dtype) * math.log(gamma)
    return transition(guided, alpha=alpha, lazy=lazy)


def _power(cache: dict[int, Tensor], t: int) -> Tensor:
    if t not in cache:
        if t % 2:
            cache[t] = _power(cache, t - 1) @ cache[1]
        else:
            half = _power(cache, t // 2)
            cache[t] = half @ half
    return cache[t]


def powers(p: Tensor, steps: Sequence[int]) -> dict[int, Tensor]:
    """Share intermediate powers across scales, including non-dyadic walks."""
    if any(type(t) is not int or t < 1 for t in steps):
        raise ValueError("walk lengths must be positive integers")
    cache = {1: p}
    return {t: _power(cache, t) for t in steps}


def first_exit(p: Tensor, same: Tensor, steps: Sequence[int]) -> dict[int, Tensor]:
    """First-exit probability by t. Q is sub-stochastic, never renormalized."""
    q = p.masked_fill(~same, 0)
    survival = p.new_ones(len(p))
    result = {}
    for t in range(1, max(steps) + 1):
        survival = q @ survival
        if t in steps:
            result[t] = 1 - survival
    return result
