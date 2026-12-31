"""Detached A7 target on frozen A0 features, with an unconstrained symmetric-logit student."""

import argparse
from itertools import combinations
from pathlib import Path

import numpy as np

from ..long_study import config, trial
from .connectivity_eval import load


def recipe():
    cfg = trial(config(Path("data/face-pilot-v1")), "A7", 43)
    graph = cfg["graph"]
    if (
        cfg["train"]["k"] != 8
        or graph["mode"] != "direct"
        or graph["steps"] != [2, 3, 4]
        or graph["weights"] != [1 / 3] * 3
        or graph["epsilon"] != 0.25
        or any(graph[k] for k in ("gamma", "alpha", "self_loops", "lazy"))
    ):
        raise ValueError("Unexpected A7 recipe")
    return graph


def transpose(x):
    return np.swapaxes(x, -1, -2)


def normalize(x):
    return x / x.sum(axis=-1, keepdims=True)


def distributions(views, graph):
    """Batch axis indexes identities. Diagonal removal occurs before mixing in A7."""
    x = views.astype(np.float64)
    x /= np.linalg.norm(x, axis=-1, keepdims=True)
    off = 1 - np.eye(x.shape[1])
    affinity = np.exp((2 * np.clip(x @ transpose(x), -1, 1) - 2) / graph["epsilon"]) * off
    direct = normalize(affinity)
    targets = {
        "direct": direct,
        "uniform": np.broadcast_to(normalize(off), direct.shape),
        "degree": normalize(affinity.sum(axis=-1)[:, None, :] * off),
    }
    mixed = np.zeros_like(direct)
    raw = np.zeros_like(direct)
    for t, weight in zip(graph["steps"], graph["weights"], strict=True):
        mass = np.linalg.matrix_power(direct, t) * off
        targets[f"step{t}"] = normalize(mass)
        mixed += weight * normalize(mass)
        raw += weight * mass
    targets["mix_first"] = normalize(raw)
    return mixed, targets


def project(target):
    """Forward-KL projection onto reversible walks without loops, with equal row weights."""
    if (
        target.ndim != 3
        or target.shape[1] != target.shape[2]
        or not np.allclose(target.sum(-1), 1.0, rtol=0, atol=1e-13)
        or np.any(np.diagonal(target, axis1=-2, axis2=-1))
        or np.any(target + np.eye(target.shape[-1]) <= 0)
    ):
        raise ValueError("Expected full support off the diagonal and stochastic rows")
    total = target + transpose(target)
    n = target.shape[-1]
    log_mass = np.zeros(target.shape[:2], dtype=np.float64)
    for _ in range(100):
        pi = normalize(np.exp(log_mass - log_mass.max(axis=1, keepdims=True)))
        fraction = pi[:, None, :] / (pi[:, :, None] + pi[:, None, :])
        fitted = total * fraction
        residual = fitted.sum(axis=-1) - 1
        if np.max(np.abs(residual)) < 1e-13:
            return fitted, pi
        # Negative Jacobian of the row residual in log stationary weights is a
        # graph Laplacian. Add the constant-mode projector to fix its gauge.
        weight = fitted * (1 - fraction)
        laplacian = np.eye(n) * weight.sum(-1, keepdims=True) - weight
        delta = np.linalg.solve(laplacian + 1 / n, residual[..., None])[..., 0]
        log_mass += delta / np.maximum(1, np.abs(delta).max(axis=1, keepdims=True) / 2)
    raise RuntimeError("Reversible fit did not converge")


def kl(target, model):
    """Per-row KL. Skip the common forbidden diagonal and use natural logs."""
    ratio = np.divide(target, model, out=np.ones_like(target), where=target > 0)
    return np.sum(target * np.log(ratio), axis=-1)


def imbalance(target):
    """Maximum absolute log cycle ratio over unordered triangles, per identity."""
    i, j, k = np.array(list(combinations(range(target.shape[-1]), 3))).T
    logp = np.log(target + np.eye(target.shape[-1]))
    odds = logp - transpose(logp)
    return np.max(np.abs(odds[:, i, j] + odds[:, j, k] + odds[:, k, i]), axis=1)


def edge_gradient(direct, teacher):
    """Conditional one-hop gradient on tied unordered logits, omitting the row average."""
    diff = direct - teacher
    return diff + transpose(diff)


def audit(views):
    graph = recipe()
    teacher, controls = distributions(views, graph)
    fit, pi = project(teacher)
    controls["projected"] = fit
    print(
        "Smallest allowed probability in the conditional audit",
        min(np.min(x[x > 0]) for x in [teacher, *controls.values()]),
    )
    row_err = np.max(np.abs(fit.sum(axis=-1) - 1))
    pair_err = np.max(np.abs(fit + transpose(fit) - (teacher + transpose(teacher))))
    flow = pi[:, :, None] * fit
    print(
        "Max row, pair and balance errors", row_err, pair_err, np.max(abs(flow - transpose(flow)))
    )
    print("Cycle error by ID (median, p95, maximum, count >1e-8), projection check")
    for name, target in [("A7", teacher), *controls.items()]:
        cycles = imbalance(target)
        fitted = fit if name == "A7" else project(target)[0]
        print(
            name,
            np.quantile(cycles, [0.5, 0.95, 1]),
            (cycles > 1e-8).sum(),
            "max |target-fit|",
            np.max(abs(target - fitted)),
        )

    direct = controls["direct"]
    grad = edge_gradient(direct, teacher)
    print("method  mean_KL  mean_TV  relative_gradient_error  row_cosine_mean  row_cosine_p05")
    for name, target in controls.items():
        candidate = edge_gradient(direct, target)
        error = np.linalg.norm(grad - candidate) / np.linalg.norm(grad)
        norm = np.linalg.norm(candidate, axis=-1) * np.linalg.norm(grad, axis=-1)
        divergence = kl(teacher, target).mean()
        tv = np.abs(teacher - target).sum(-1).mean() / 2
        if (norm == 0).any():
            print(name, divergence, tv, error, "undefined")
        else:
            cosine = (grad * candidate).sum(-1) / norm
            print(name, divergence, tv, error, cosine.mean(), np.quantile(cosine, 0.05))

    offset = sum(
        w * kl(controls[f"step{t}"], teacher).mean()
        for w, t in zip(graph["weights"], graph["steps"], strict=True)
    )
    floor = kl(teacher, fit)
    print(
        "Scale disagreement, reversible floor, conditional direct KL",
        offset,
        floor.mean(),
        kl(teacher, direct).mean(),
    )
    print("Per-ID mean projection KL median, p95, max", np.quantile(floor.mean(1), [0.5, 0.95, 1]))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path("runs/face-connectivity-v1"))
    _, (views, _) = load(parser.parse_args().root)
    audit(views[:, 12:])
