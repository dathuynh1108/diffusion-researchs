"""Paired same-image mirror verification on the two-light MUCT camera protocol."""

import argparse
from pathlib import Path

import numpy as np
import torch

from . import (
    camera_extract,
    camera_scores,
    camera_study,
    image_fit_data,
    image_train,
    metric_encode,
    metric_study,
    quality_features,
    quality_mirror,
    quality_muct,
)


@torch.inference_mode()
def _extract(runs, device="cpu"):
    """Replay every original before using it alongside its horizontal reflection."""
    original, work = runs / "graph_full", runs / "multiview"
    crops = camera_extract.checked(work / "muct", "crops")
    if crops.dtype != np.uint8 or crops.shape[1:] != (2, 5, 112, 112, 3):
        raise ValueError("Expected two lighting sets of five RGB crops")
    pixels = crops.reshape(len(crops), 10, 112, 112, 3)
    mirror = np.flip(pixels, axis=3).copy()
    panels, audit = {}, []
    for seed in image_train.SEEDS:
        source = original / "results" / f"seed-{seed}"
        model = image_fit_data._encoder(source, seed, "A0").eval().to(device)
        saved = camera_study._panel("a0", seed, original, work)
        x = saved.reshape(len(crops), 10, 512)
        replay = metric_encode._encode(model, pixels, device)
        errors = quality_features._compare(x, replay)
        flip = metric_encode._encode(model, mirror, device)
        check = metric_encode._check(model.cpu(), mirror, flip)
        panels[seed] = x, flip
        audit.append(
            {
                "seed": seed,
                "device": str(device),
                "images": len(crops) * 10,
                "checkpoint": image_train.sha(source / "A0/final.pt"),
                **errors,
                "flip_check_l2": check["max_l2"],
            }
        )
        print(seed, errors, flush=True)
    return panels, audit


def _variants(x, flip, axis):
    """Permute the diagnostic weights separately in calibration and evaluation."""
    indices = camera_scores.split(np.arange(len(x)))
    restore = np.argsort(np.concatenate(indices))
    parts = [quality_mirror.variants(x[i], flip[i], axis) for i in indices]
    for left, right in zip(*parts, strict=True):
        key, a, scale = left
        other, b, factor = right
        if (key, scale) != (other, factor) or scale not in (1, 8):
            raise ValueError("Inconsistent mirror methods")
        z = np.concatenate((a, b))[restore]
        yield key, z.reshape(len(z), 2, 5, z.shape[-1]), scale


def _measure(runs, panels, *, reps=2000):
    n = len(panels[image_train.SEEDS[0]][0])
    draws = camera_scores._draws(n // 2, n - n // 2, reps, 7843, 5)
    estimates = {}
    for seed in image_train.SEEDS:
        x, flip = panels[seed]
        if x.shape != flip.shape or x.shape[:2] != (n, 10):
            raise ValueError("Expected paired MUCT panels in lighting and camera order")
        axis = quality_mirror.axis(runs, seed)
        for key, z, scale in _variants(x, flip, axis):
            result = quality_muct._evaluate(z, draws, inverse=scale != 1)
            estimates.setdefault(key, []).append(result)
    if any(len(group) != len(image_train.SEEDS) for group in estimates.values()):
        raise ValueError("Incomplete seed coverage")
    return {k: np.mean(v, axis=0) for k, v in estimates.items()}


def _report(runs, out, panels, audit, *, reps=2000):
    rates = _measure(runs, panels, reps=reps)
    n = len(panels[image_train.SEEDS[0]][0])
    n -= n // 2
    rows, effects = [], []
    for i, (s, k) in enumerate(zip(camera_scores.STRATA, (5, 20, 25), strict=True)):
        info = {
            "stratum": s,
            "genuine": n * k,
            "impostors": n * (n - 1) * k,
            "draws": reps,
        }
        for key, values in rates.items():
            rows.append({"method": key, **info, **quality_muct._summary(values[i])})
            if key != "angular":
                diff = rates["angular"][i] - values[i]
                effects.append(
                    {
                        "lhs": "angular",
                        "rhs": key,
                        **info,
                        **quality_muct._summary(diff),
                    }
                )
    out.mkdir(parents=True, exist_ok=False)
    metric_study._save(out / "scores.csv", rows)
    metric_study._save(out / "effects.csv", effects)
    metric_study._save(out / "audit.csv", audit)


def run(runs: Path, out: Path, device="cpu"):
    if out.exists():
        raise FileExistsError(out)
    _report(runs, out, *_extract(runs, device))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--runs", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--device", choices=("mps", "cpu"), default="cpu")
    torch.set_num_threads(2)
    run(**vars(parser.parse_args()))
