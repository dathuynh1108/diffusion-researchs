"""Separate lighting-group, camera and interaction scatter before attenuation."""

import argparse
from pathlib import Path

import numpy as np

from . import (
    camera_scores,
    camera_study,
    image_train,
    metric_head,
    metric_study,
    pose_shared,
)
from .quality_alignment import _unit

STRENGTHS = (1, 10, 30, 100, 300, 1000)
WEIGHTS = {
    "wccn": (1, 1, 1),
    "camera": (1, 0, 0),
    "light": (0, 1, 0),
    "interaction": (0, 0, 1),
    "no_camera": (0, 1, 1),
    "no_light": (1, 0, 1),
    "additive": (1, 1, 0),
    "half_camera": (0.5, 1, 1),
    "half_light": (1, 0.5, 1),
    "half_interaction": (1, 1, 0.5),
    "double_camera": (2, 1, 1),
    "double_light": (1, 2, 1),
    "double_interaction": (1, 1, 2),
}


def components(x):
    if x.ndim != 4 or x.shape[1:3] != (2, 5):
        raise ValueError("Expected two lighting groups and five camera positions")
    residual = x - x.mean(axis=(1, 2), keepdims=True)
    camera = residual.mean(axis=1, keepdims=True)
    light = residual.mean(axis=2, keepdims=True)
    interaction = residual - camera - light
    return np.stack(
        [
            2 * metric_head._gram(camera),
            5 * metric_head._gram(light),
            metric_head._gram(interaction),
        ]
    )


def basis(blocks, weights):
    s = metric_head._unit_trace(np.einsum("i,ijk->jk", weights, blocks))
    eigen, axes = np.linalg.eigh(s)
    return eigen.clip(min=0), axes


def screen(fit, val):
    x = _unit(fit)
    dims = x.shape[-1]
    blocks = components(x)
    centered = _unit(val) - x.mean(axis=(0, 1, 2))
    for name, weights in WEIGHTS.items():
        eigen, axes = basis(blocks, weights)
        projections = centered @ axes
        for lam in STRENGTHS:
            # An orthogonal rotation after rescaling would not change cosine.
            z = _unit(projections / np.sqrt(1 + lam * dims * eigen))
            _, scores = camera_scores.evaluate(z, z, reps=0)
            yield {
                "method": name,
                "strength": lam,
                **{k: scores[k]["log_tar"][0] for k in camera_scores.STRATA},
            }


def run(runs, out):
    rows = []
    for seed in image_train.SEEDS:
        panel = camera_study._panel("a0", seed, runs / "graph_full", runs / "multiview")
        rows.extend(
            {"seed": seed, **row} for row in screen(*pose_shared._development(panel))
        )
    out.mkdir(parents=True)
    metric_study._save(out / "validation.csv", rows)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("runs", "out"):
        parser.add_argument("--" + name, type=Path, required=True)
    run(**vars(parser.parse_args()))
