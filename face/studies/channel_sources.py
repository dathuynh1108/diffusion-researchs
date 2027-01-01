"""Development-only checks of channel regression and spectral shrinkage."""

import argparse
from pathlib import Path

import numpy as np

from . import channel_transfer as ct
from . import image_train, metric_head, metric_study
from .quality_alignment import _unit


def differences(x, name):
    view = x.reshape(len(x), 3, 2, 5, -1)
    if name == "light":
        return view - view.mean(2, keepdims=True)
    if name == "camera":
        return view - view.mean(3, keepdims=True)
    if name == "adjacent":
        return np.diff(x, axis=2)
    within = x - x.mean(2, keepdims=True)
    if name == "condition":
        return within.mean(0, keepdims=True)
    if name == "interaction":
        return within - within.mean(0, keepdims=True)
    if name == "channel":
        return within
    raise ValueError("Unknown component")


def alternatives(z, u, panel):
    d = z.shape[-1]
    yield "matched", u, np.zeros((d, d))
    yield "self", z, ct.regression(z, z, "channel")
    extra = ("light", "camera") if panel == "muct" else ("adjacent",)
    for name in ("channel", "condition", "interaction", *extra):
        a, b = (differences(x, name).reshape(-1, d) for x in (u, z))
        gram = a.T @ a
        system = gram + np.trace(gram) / d * np.eye(d)
        yield name, u, np.linalg.solve(system, a.T @ b)
        if name == "channel":
            centers = u.mean((1, 2))
            centers -= centers.mean(0)
            penalty = np.trace(gram) * metric_head._unit_trace(centers.T @ centers)
            for factor in (1, 10):
                yield (
                    f"center_penalty_{factor}",
                    u,
                    np.linalg.solve(system + factor * penalty, a.T @ b),
                )


def screen(runs, panel, seed):
    train, val, _ = ct.split(panel)
    z, u = ct.features(runs, panel, seed)
    for name, aux, B in alternatives(z[train], u[train], panel):
        r = z[train] - aux @ B
        proxy = z if name == "self" else u
        v = z[val, 0] - proxy[val, 0] @ B - r[:, 0].mean((0, 1))
        d = r.shape[-1]
        scatter = metric_head._within(r.reshape(len(r), -1, d))
        eig, axes = np.linalg.eigh(d * metric_head._unit_trace(scatter))
        base = v @ axes
        powers = (0.25, 0.5, 0.75, 1) if name in ct.PRIMARY else (0.5,)
        for power in powers:
            for strength in ct.GRID:
                x = _unit(base * (1 + strength * eig.clip(min=0)) ** (-power))
                area = ct.calibrate(ct.pairs(x, np.ones((5, 5), bool)))[0]
                yield {
                    "panel": panel,
                    "seed": seed,
                    "method": name,
                    "power": power,
                    "strength": strength,
                    "log_tar": area,
                }


def run(runs, out):
    rows = []
    best = []
    for panel in ("muct", "fei"):
        for seed in image_train.SEEDS:
            rows.extend(screen(runs, panel, seed))
        keys = dict.fromkeys(
            (r["method"], r["power"]) for r in rows if r["panel"] == panel
        )
        for name, power in keys:
            subset = [
                r
                for r in rows
                if (r["panel"], r["method"], r["power"]) == (panel, name, power)
            ]
            means = [
                np.mean([r["log_tar"] for r in subset if r["strength"] == s])
                for s in ct.GRID
            ]
            best.append(
                {
                    "panel": panel,
                    "method": name,
                    "power": power,
                    "strength": ct.GRID[np.argmax(means)],
                    "log_tar": max(means),
                }
            )
    out.mkdir(parents=True)
    metric_study._save(out / "validation.csv", rows)
    metric_study._save(out / "best.csv", best)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--runs", type=Path, default=Path("runs"))
    parser.add_argument("--out", type=Path, required=True)
    run(**vars(parser.parse_args()))
