"""One in-place FP32 SGD step on a caller-restored ArcFace branch."""

import math

import torch
from torch.nn import functional as F


def _norm(grads):
    # Equivalent to one concatenated L2 norm, without allocating a flat model.
    return torch.stack([g.norm() for g in grads if g is not None]).norm()


@torch.enable_grad()
def step(model, optimizer, images, labels, triples, lr=0.01, ratio=0.1):
    """Apply one A0 or norm-matched triplet update with the restored SGD state.

    Each triple indexes an anchor, a genuine image and an impostor in images.
    The clipped delta compares gradients before momentum and weight decay.
    A0 uses zero for all auxiliary diagnostics, including the undefined cosine.
    """
    if not model.training or not isinstance(optimizer, torch.optim.SGD):
        raise ValueError("Expected a training-mode model and a restored SGD optimizer")
    if not (math.isfinite(lr) and lr > 0 and math.isfinite(ratio) and ratio >= 0):
        raise ValueError("Expected a positive LR and nonnegative gradient ratio")
    if triples is not None:
        if triples.dtype != torch.long or triples.shape != (32, 3):
            raise ValueError("Expected 32 integer triples")
        triples = triples.to(labels.device)
        if ((triples < 0) | (triples >= len(labels))).any():
            raise ValueError("Triple index out of bounds")
        a, p, n = triples.unbind(1)
        if ((a == p) | (labels[a] != labels[p]) | (labels[a] == labels[n])).any():
            raise ValueError("Expected distinct genuine images and a different-ID impostor")

    params = [x for x in model.parameters() if x.requires_grad]
    if any(x.dtype != torch.float32 for x in params):
        raise ValueError("Expected FP32 parameters")
    optimizer.zero_grad(set_to_none=True)
    with torch.autocast(device_type=images.device.type, enabled=False):
        raw, base = model(images.float(), labels)
        base_grad = torch.autograd.grad(
            base, params, retain_graph=triples is not None, allow_unused=True
        )
        base_norm = _norm(base_grad)
        aux_loss = aux_norm = scale = grad_cosine = 0.0
        if triples is None:
            for param, g in zip(params, base_grad, strict=True):
                param.grad = g
        else:
            features = F.normalize(raw.float(), dim=1)
            positive = (features[a] * features[p]).sum(1)
            negative = (features[a] * features[n]).sum(1)
            aux = F.softplus((negative - positive) / 0.125).mean()
            aux_grad = torch.autograd.grad(aux, params, allow_unused=True)
            aux_norm = _norm(aux_grad)
            if not (base_norm > 0 and aux_norm > 0 and torch.isfinite(aux_norm)):
                raise FloatingPointError("Cannot match a zero or nonfinite gradient")
            scale = ratio * base_norm / aux_norm
            dot = sum(
                x.flatten().dot(y.flatten())
                for x, y in zip(base_grad, aux_grad, strict=True)
                if x is not None and y is not None
            )
            grad_cosine = dot / (base_norm * aux_norm)
            aux_loss = aux.detach()
            # Reuse auxiliary storage for the joint gradient. The head receives
            # no direct auxiliary derivative but participates in global clipping.
            for param, x, y in zip(params, base_grad, aux_grad, strict=True):
                if y is None:
                    param.grad = None if x is None else x.clone()
                else:
                    param.grad = y.mul_(scale)
                    if x is not None:
                        param.grad.add_(x)

    joint_norm = torch.nn.utils.clip_grad_norm_(params, 5.0, error_if_nonfinite=True)
    clipped_delta_norm = 0.0
    if triples is not None:
        # Match clip_grad_norm_'s denominator and reuse the base buffers.
        factor = (5.0 / (base_norm + 1e-6)).clamp(max=1.0)
        delta = [
            param.grad if g is None else g.mul_(factor).sub_(param.grad)
            for param, g in zip(params, base_grad, strict=True)
        ]
        clipped_delta_norm = _norm(delta)
        del delta
    del base_grad
    for group in optimizer.param_groups:
        group["lr"] = lr
    optimizer.step()
    return {
        "base_loss": float(base.detach()),
        "aux_loss": float(aux_loss),
        "base_norm": float(base_norm),
        "aux_norm": float(aux_norm),
        "scale": float(scale),
        "grad_cosine": float(grad_cosine),
        "joint_norm": float(joint_norm),
        "clipped_delta_norm": float(clipped_delta_norm),
        "lr": float(lr),
    }
