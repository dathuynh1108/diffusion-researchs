"""Can the response to reflection identify acquisition noise without paired people?"""

import argparse
from pathlib import Path

import numpy as np
import torch

from . import (
    camera_scores,
    camera_study,
    image_train,
    metric_head,
    metric_study,
    pose_diffuse,
    pose_shared,
    quality_mirror_muct,
)
from .quality_alignment import _unit

GRID = (1, 10, 30, 100, 300, 1000)


def head_inputs(x, flip, both):
    x, flip = _unit(x), _unit(flip)
    if x.ndim != 4 or x.shape != flip.shape:
        raise ValueError("Expected matching [owners, light, camera, width] views")
    return _unit(x + flip) if both else x


def scatters(x, flip, both):
    z = head_inputs(x, flip, both)
    center = z.mean(axis=(0, 1, 2))
    n, d = len(z), z.shape[-1]
    total = metric_head._gram(z - center)
    w = metric_head._within(z.reshape(n, -1, d))
    odd = metric_head._gram((_unit(x) - _unit(flip)) / 2)
    aug = np.concatenate([_unit(x), _unit(flip)], axis=1).reshape(n, -1, d)
    aug_w = metric_head._within(aug)
    total_aug = metric_head._gram(aug - aug.mean(axis=(0, 1)))
    for name, cov in [
        ("total", total),
        ("wccn", w),
        ("odd", odd),
        ("augmented", aug_w),
        ("total_aug", total_aug),
    ]:
        yield name, center, metric_head._unit_trace(cov)
    for name, cov in [("total", total), ("wccn", w)]:
        for a in (0.1, 1, 10):
            scatter = metric_head._unit_trace(cov) + a * metric_head._unit_trace(odd)
            yield f"{name}_odd_{a}", center, scatter / (1 + a)


def screen(fit, validation, seed):
    for both in (False, True):
        val = head_inputs(*validation, both)
        for name, center, cov in scatters(*fit, both):
            eig, axes = np.linalg.eigh(cov)
            base = (val - center) @ axes
            for strength in GRID:
                z = _unit(base / np.sqrt(1 + strength * len(eig) * eig.clip(min=0)))
                _, scores = camera_scores.evaluate(z, z, reps=0)
                yield {
                    "seed": seed,
                    "method": ("two_" if both else "one_") + name,
                    "strength": strength,
                    **{
                        "log_tar_" + k: scores[k]["log_tar"][0]
                        for k in camera_scores.STRATA
                    },
                }


def extract(runs, device):
    panels, audit = quality_mirror_muct._extract(runs, device)
    for seed, (_, flip) in panels.items():
        with (runs / f"quality/muct-flip-{seed}.npy").open("xb") as f:
            np.save(f, flip, allow_pickle=False)
    return audit


def data(runs, seed):
    raw = camera_study._panel("a0", seed, runs / "graph_full", runs / "multiview")
    flip = np.load(runs / f"quality/muct-flip-{seed}.npy", allow_pickle=False).reshape(
        raw.shape
    )
    if not np.allclose(np.linalg.norm(flip, axis=-1), 1, rtol=0, atol=1e-6):
        raise ValueError("Expected unit mirror vectors")
    return raw, flip


def run(runs, out):
    rows = []
    for seed in image_train.SEEDS:
        fit, val = zip(
            *(pose_shared._development(panel) for panel in data(runs, seed)),
            strict=True,
        )
        rows.extend(screen(fit, val, seed))
        print(seed, flush=True)
    means = list(pose_shared._means(rows))
    out.mkdir(parents=True)
    metric_study._save(out / "validation.csv", rows + means)
    metric_study._save(out / "best.csv", pose_diffuse._best(means))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("runs", "out"):
        parser.add_argument("--" + name, type=Path, required=True)
    parser.add_argument("--extract", action="store_true")
    args = parser.parse_args()
    torch.set_num_threads(2)
    if args.extract:
        extract(args.runs, "mps")
    run(args.runs, args.out)
