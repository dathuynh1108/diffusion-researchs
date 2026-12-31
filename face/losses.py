"""Training-only face objectives. All walks are local to the current batch/rank."""

import math

import torch
import torch.nn.functional as F
from torch import Tensor

from .experiments import scales
from .graph import first_exit, log_affinity, powers, teacher_transition, transition

_RESIDUAL_MODES = {"residual", "cosine_residual", "degree_residual", "pooled_positive"}
MODES = {"supcon", "mass", "uniform", "align", "direct"} | _RESIDUAL_MODES
_FLOOR = 1e-12


def row_kl(student: Tensor, teacher: Tensor) -> Tensor:
    """KL(teacher || student) per row. Forbidden teacher edges have zero mass."""
    teacher = teacher.detach()
    log_ratio = teacher.clamp_min(_FLOOR).log() - student.clamp_min(_FLOOR).log()
    return (teacher * log_ratio).sum(-1)


def _mean(rows: Tensor, valid: Tensor) -> Tensor:
    # A batch with no eligible anchors contributes a differentiable zero.
    return rows.masked_fill(~valid, 0).sum() / valid.sum().clamp_min(1)


def _counts(valid: Tensor) -> dict[str, Tensor]:
    n = valid.sum()
    return {
        "valid_anchors": n,
        "invalid_anchors": len(valid) - n,
        "no_valid_batch": (n == 0).float(),
    }


@torch.no_grad()
def _diagnostics(
    student: Tensor,
    same: Tensor,
    positive: Tensor,
    exits: Tensor,
    valid: Tensor,
) -> dict[str, Tensor]:
    """Measure the feature-only student walk, never the hard teacher's zero leakage."""
    entropy = -(student * student.clamp_min(_FLOOR).log()).sum(-1)
    rows = {
        "entropy": entropy,
        "effective_neighbors": entropy.exp(),
        "self_mass": student.diagonal(),
        "leak": student.masked_fill(same, 0).sum(-1),
        "first_exit": exits,
        "nonself_positive": student.masked_fill(~positive, 0).sum(-1),
        "below_floor_mass": student.masked_fill(student >= _FLOOR, 0).sum(-1),
    }
    return {name: _mean(values, valid) for name, values in rows.items()}


def auxiliary(z: Tensor, labels: Tensor, cfg: dict) -> tuple[Tensor, dict[str, Tensor]]:
    """Return the unscaled auxiliary loss and detached aggregate diagnostics.

    The trainer handles A0, the global beta and the zero-beta bypass.
    """
    if z.ndim != 2 or len(z) == 0 or labels.shape != (len(z),) or z.device != labels.device:
        raise ValueError("expected features [B,D] and labels [B] on one device, B > 0")
    if cfg["mode"] not in MODES:
        raise ValueError(f"unknown auxiliary mode: {cfg['mode']}")
    with torch.autocast(device_type=z.device.type, enabled=False):
        return _batch_loss(z, labels, cfg)


def _batch_loss(z: Tensor, labels: Tensor, cfg: dict) -> tuple[Tensor, dict[str, Tensor]]:
    mode = cfg["mode"]
    gamma = cfg.get("gamma", 0.0)
    multiplier = cfg.get("conditional_multiplier", 1.0)
    if type(multiplier) not in (int, float) or not math.isfinite(multiplier) or multiplier < 0:
        raise ValueError("conditional_multiplier must be a finite nonnegative number")
    if multiplier != 1 and (mode != "align" or gamma != 0):
        raise ValueError("conditional_multiplier requires a hard align teacher (gamma=0)")
    eps = cfg.get("epsilon", 0.25)
    eye = torch.eye(len(z), dtype=torch.bool, device=z.device)
    same = labels[:, None] == labels[None, :]
    positive = same & ~eye
    valid = positive.any(-1)
    if mode in _RESIDUAL_MODES:
        return _residual_loss(z, positive, cfg)
    if mode == "supcon":
        # A1: log K_ij = cosine_ij / (epsilon/2) + const. Self is excluded.
        logits = log_affinity(z, eps).masked_fill(~valid[:, None], 0)
        logs = logits.log_softmax(-1).masked_fill(~positive, 0)
        return _mean(-logs.sum(-1) / positive.sum(-1).clamp_min(1), valid), _counts(valid)

    steps, weights = scales(cfg)
    graph = {"alpha": cfg.get("alpha", 0.0), "lazy": cfg.get("lazy", False)}
    log_k = log_affinity(z, eps, self_loops=cfg.get("self_loops", False))
    px = transition(log_k, **graph)
    # A7 needs higher-order student powers for diagnostics only.
    student = powers(px.detach() if mode == "direct" else px, steps)
    exits = first_exit(px.detach(), same, steps)
    if mode != "mass":
        py = teacher_transition(log_k, same, gamma=gamma, uniform=mode == "uniform", **graph)
        teacher = powers(py, steps)

    stats = {}
    total = px.new_zeros(())
    eligible = torch.zeros_like(valid)
    for t, weight in zip(steps, weights, strict=True):
        s = student[t]
        active = valid
        diagnostics = _diagnostics(s, same, positive, exits[t], valid)
        if mode == "mass":
            # A2/A3: same identity includes returning to the anchor at t > 1.
            rows = -s.masked_fill(~same, 0).sum(-1).clamp_min(_FLOOR).log()
        else:
            target = teacher[t]
            prediction = s
            if mode == "direct":
                # A7: remove the teacher diagonal before matching the one-hop
                # student. A two-node teacher can return entirely to itself.
                target = target.masked_fill(eye, 0)
                mass = target.sum(-1, keepdim=True)
                active = valid & (mass[:, 0] > _FLOOR)
                target = target / mass.clamp_min(_FLOOR)
                prediction = px
            rows = row_kl(prediction, target)
            diagnostics["clamped_teacher_mass"] = _mean(
                target.masked_fill(prediction.detach() >= _FLOOR, 0).sum(-1), active
            )
            if mode == "uniform" or (gamma == 0 and mode == "align"):
                # KL(T || S) = -log S(same) + KL(T || S conditioned on same).
                # Only A5v2 needs the mass term on the backward path.
                source = s if multiplier != 1 else s.detach()
                mass_nll = -source.masked_fill(~same, 0).sum(-1).clamp_min(_FLOOR).log()
                diagnostics["conditional_kl"] = _mean(rows.detach() - mass_nll.detach(), active)
                if multiplier != 1:
                    # In the standard one-hop case the conditional KL vanishes.
                    # Avoid amplifying cancellation error from the two estimates.
                    if t == 1 and graph["alpha"] == 0 and not graph["lazy"]:
                        rows = mass_nll
                    else:
                        rows = mass_nll + multiplier * (rows - mass_nll)
        term = _mean(rows, active)
        total = total + weight * term
        if weight > 0:
            eligible |= active
        diagnostics["loss"] = term.detach()
        diagnostics.update(_counts(active))
        stats.update({f"t{t}/{key}": value for key, value in diagnostics.items()})
    stats.update(_counts(eligible))
    return total, stats


def _pooled_delta(logits: Tensor, positive: Tensor, valid: Tensor) -> Tensor:
    """Compare positives to one shared batch mean affinity, in per-anchor units."""
    eligible = positive & valid[:, None]
    n = eligible.sum().clamp_min(1)
    masked = logits.masked_fill(~eligible, -torch.inf)
    # Subtract a common constant before exponentiation. A tied batch is exactly zero.
    largest = masked.max().masked_fill(~eligible.any(), 0)
    kernel = (masked - largest).exp()
    ratio = kernel / (kernel.sum().clamp_min(1) / n)
    return ((1 - ratio) * valid.sum().to(logits.dtype) / n).masked_fill(~eligible, 0)


def _residual_loss(z: Tensor, positive: Tensor, cfg: dict) -> tuple[Tensor, dict[str, Tensor]]:
    """Attract positives that receive extra mass relative to one-hop similarity.

    Controls replace the finite walk with uniform or degree-weighted positives.
    All weights are detached before taking the mean cosine distance.
    """
    if any(cfg.get(k, 0) for k in ("gamma", "alpha", "lazy", "self_loops")):
        raise ValueError("Residual objectives require a hard teacher and no self loops")
    unit = F.normalize(z if z.dtype == torch.float64 else z.float(), dim=1)
    distance = 1 - (unit @ unit.T).clamp(-1, 1)
    with torch.no_grad():
        valid = positive.sum(1) >= 2
        logits = log_affinity(z, cfg.get("epsilon", 0.25)).masked_fill(~positive, -torch.inf)
        if cfg["mode"] == "residual":
            one = transition(logits)
            steps, weights = scales(cfg)
            if min(steps) < 2:
                raise ValueError("Residual target requires depths above one")
            walk = powers(one, steps)
            target = torch.zeros_like(one)
            for t, weight in zip(steps, weights, strict=True):
                endpoints = walk[t].masked_fill(~positive, 0)
                target.add_(F.normalize(endpoints, p=1, dim=1), alpha=weight)
            delta = target - one
        elif cfg["mode"] == "degree_residual":
            # A symmetric affinity has stationary mass proportional to degree.
            # Exclude the anchor only after computing each destination's degree.
            log_degree = torch.logsumexp(logits, dim=1)
            target = transition(log_degree[None, :].masked_fill(~positive, -torch.inf))
            delta = target - transition(logits)
        elif cfg["mode"] == "pooled_positive":
            delta = _pooled_delta(logits, positive, valid)
        else:
            target = F.normalize(positive.to(unit.dtype), p=1, dim=1)
            delta = target - transition(logits)
        # Mask roundoff at tied affinity rows before normalizing a tiny mass.
        w = torch.where(valid[:, None] & positive & (delta > 1e-7), delta, 0)
        total = w.sum()
        active = w.sum(1) > 0
        stats = _counts(active)
        stats.update(
            positive_gain=total / len(z),
            weighted_pairs=(w > 0).sum().float(),
            # Even one retained gain can have a square below the log floor.
            effective_pairs=total.square() / w.square().sum().clamp_min(torch.finfo(w.dtype).tiny),
        )
    return (w * distance).sum() / total.clamp_min(_FLOOR), stats
