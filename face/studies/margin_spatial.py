"""Train the full affine readout via its Gram matrix, on development owners only."""

import argparse
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F

from . import channel_transfer as ct
from . import (
    image_train,
    margin_geometry,
    metric_study,
    readout,
    readout_dev,
    readout_features,
)
from .quality_alignment import _unit

STEPS = (1, 3, 6)
FIRST_MOVE = 0.02
STRENGTHS = {"muct": 100, "fei": 10}


def centered_kernel(block):
    """(X - mu)(X_train - mu)^T with mu the training originals' global mean."""
    gram = block.space
    anchors = np.arange(block.fit_size).reshape(-1, 3, block.views)[:, 0].ravel()
    mean = gram[anchors].mean(0)
    return gram - gram[:, anchors].mean(1, keepdims=True) - mean + mean[anchors].mean()


def start(block, method):
    y = block.y
    if method == "spatial":
        _, _, head = block.adapt("spatial")
        y = y - head.predict(block.space, block.pool)
    elif method != "affine":
        raise ValueError("Unknown initialization")
    y = y - block.train(y)[:, 0].mean((0, 1))
    centers = _unit(_unit(block.train(y)).mean((1, 2)))
    return y, centers


def gradient(y, centers, labels, margins):
    x = y.detach().requires_grad_()
    cosine = F.normalize(x) @ centers.T
    logits = margin_geometry.relative_logits(cosine, labels, margins)
    ce = F.cross_entropy(logits, labels)
    (g,) = torch.autograd.grad(ce, x)
    with torch.no_grad():
        probability = logits.softmax(1)
        rivals = probability.scatter(1, labels[:, None], 0.0)
        mass = rivals.sum()
        effective = (rivals * margins[labels]).sum() / mass
    return g, ce.item(), (mass / len(y)).item(), effective.item()


def train(kernel, initial, centers, table, reference):
    """Full batch GD with fixed class proxies and LR matched at the first step."""
    m = 30 * len(centers)
    labels = torch.arange(len(centers)).repeat_interleave(30)
    y = torch.from_numpy(initial.copy())
    c = torch.from_numpy(centers)
    margins = torch.from_numpy(table).to(c.dtype)
    initial_norm = torch.linalg.vector_norm(y[:m])
    for step in range(max(STEPS) + 1):
        g, ce, mass, angle = gradient(y[:m], c, labels, margins)
        if step == 0:
            if reference is None:
                reference = g
            # Cosine of *parameter* gradients X.T @ g, not of feature gradients.
            d = kernel[:m] @ g
            shared = kernel[:m] @ reference
            grad_cos = (
                (d * reference).sum()
                / ((g * d).sum() * (reference * shared).sum()).sqrt()
            ).item()
            lr = FIRST_MOVE * initial_norm / torch.linalg.vector_norm(d)
            if not torch.isfinite(lr) or mass < 1e-10:
                raise ArithmeticError("No measurable training signal")
        if step in (0, *STEPS):
            move = (
                torch.linalg.vector_norm(y[:m] - torch.from_numpy(initial[:m]))
                / initial_norm
            )
            yield (
                step,
                y.numpy().copy(),
                reference,
                {
                    "ce": ce,
                    "rival_mass": mass,
                    "active_margin": angle,
                    "grad_cos": grad_cos,
                    "move": move.item(),
                    "lr": lr.item(),
                },
            )
        if step < max(STEPS):
            y -= lr * (kernel @ g)


def evaluate(block, values, panel):
    fit = block.train(values)
    model = ct.fit(fit, block.train(block.u), "matched")
    val = block.validation(values) - model.mu_z
    mask = ct.layout(panel, None)[2]
    return {
        "plain": ct.calibrate(ct.pairs(_unit(val), mask))[0],
        "wccn": ct.calibrate(
            ct.pairs(_unit(val @ model.matrix(STRENGTHS[panel])), mask)
        )[0],
    }


def fit(block, panel, seed, controls=False):
    kernel = torch.from_numpy(centered_kernel(block))
    for source in ("affine", "spatial"):
        initial, centers = start(block, source)
        reference = None
        origin = evaluate(block, initial, panel)
        tables = margin_geometry.tables(centers)
        if controls:
            tables = {k: tables[k] for k in ("fixed", "direct")}
            tables.update(margin_geometry.controls(centers))
        for method, table in tables.items():
            for step, values, fixed, info in train(
                kernel, initial, centers, table, reference
            ):
                if method == "fixed":
                    reference = fixed
                if reference is None:
                    raise ValueError("Missing reference gradient")
                scores = origin if not step else evaluate(block, values, panel)
                yield {
                    "panel": panel,
                    "seed": seed,
                    "source": source,
                    "method": method,
                    "step": step,
                    **info,
                    **scores,
                }


def summary(rows):
    for panel in STRENGTHS:
        for source in ("affine", "spatial"):
            group = [r for r in rows if r["panel"] == panel and r["source"] == source]
            for step in (0, *STEPS):
                at_step = [r for r in group if r["step"] == step]
                areas = {
                    method: np.array(
                        [r["wccn"] for r in at_step if r["method"] == method]
                    )
                    for method in dict.fromkeys(r["method"] for r in at_step)
                }
                for method, values in areas.items():
                    subset = [r for r in at_step if r["method"] == method]
                    if [r["seed"] for r in subset] != list(image_train.SEEDS):
                        raise ValueError("Incomplete seed group")
                    yield {
                        "panel": panel,
                        "source": source,
                        "method": method,
                        "step": step,
                        **{
                            k: np.mean([r[k] for r in subset])
                            for k in (
                                "ce",
                                "rival_mass",
                                "active_margin",
                                "grad_cos",
                                "move",
                                "plain",
                                "wccn",
                            )
                        },
                        "delta_fixed": (values - areas["fixed"]).mean(),
                        "delta_direct": (values - areas["direct"]).mean(),
                        "wins_fixed": int((values > areas["fixed"]).sum()),
                        "wins_direct": int((values > areas["direct"]).sum()),
                    }


def run(runs, out, controls=False):
    if out.exists():
        raise FileExistsError(out)
    rows = []
    for panel in STRENGTHS:
        _, train_rows, val = next(readout_dev.partition(runs, panel))
        for seed in image_train.SEEDS:
            data = readout.Inputs.build(*readout_features.load(runs, panel, seed))
            block = data.block(train_rows, val)
            del data
            rows.extend(fit(block, panel, seed, controls))
            print(panel, seed, flush=True)
    out.mkdir(parents=True)
    metric_study._save(out / "points.csv", rows)
    metric_study._save(out / "summary.csv", list(summary(rows)))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--runs", type=Path, default=Path("runs"))
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--controls", action="store_true")
    torch.set_num_threads(2)
    run(**vars(parser.parse_args()))
