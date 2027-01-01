"""Paired pixel-intensity intervention with frozen models, see CHANNEL_EXPOSURE.md."""

import argparse
import copy
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch

from . import (
    camera_scores,
    channel_conditions,
    image_fit_data,
    image_train,
    metric_study,
)
from . import channel_transfer as ct
from . import transfer_features as tf
from .quality_alignment import _unit

REPORT = Path(__file__).resolve().parents[1] / "reports/digiface/transfer"


def variants(pixels):
    import cv2

    if pixels.dtype != np.uint8 or pixels.shape[1:] != (10, 112, 112, 3):
        raise ValueError("Expected ten aligned crops")
    dark = np.rint(pixels.astype(float) * 0.55).astype(np.uint8)
    blur = np.empty_like(pixels[:, 5:], order="C")
    for i, x in enumerate(pixels[:, 5:].reshape(-1, 112, 112, 3)):
        low = cv2.resize(x, (32, 32), interpolation=cv2.INTER_AREA)
        blur.reshape(-1, 112, 112, 3)[i] = cv2.resize(
            low, (112, 112), interpolation=cv2.INTER_LINEAR
        )
    return dark, blur.reshape(-1, 10, 112, 112, 3)


@torch.inference_mode()
def extract(runs, seed, images):
    cpu = image_fit_data._encoder(
        runs / f"graph_full/results/seed-{seed}", seed, "A0"
    ).eval()
    m = copy.deepcopy(cpu).to("mps")
    features = []
    checks = []
    for pixels in images:
        data = tf._stream(m, pixels, torch.device("mps"))
        checks.append(max(tf._cpu_replay(cpu, pixels, data).values()))
        features.append((_unit(data["z"]), data["u11"].astype(float)))
    features[1] = tuple(x.reshape(len(images[0]), 5, -1) for x in features[1])
    return features, max(checks)


def panels(clean, dark, blur):
    def replace(pair):
        return tuple(
            np.concatenate([a[:, :5], b[:, -5:]], axis=1)
            for a, b in zip(clean, pair, strict=True)
        )

    return {
        "clean": clean,
        "dark": replace(dark),
        "both_dark": dark,
        "blur": replace(blur),
    }


def evaluate(runs, panel):
    train, val, test = ct.split(panel)
    weights = camera_scores._draws(len(val), len(test), 2000, 8103, 5)[1]
    imgs = variants(tf._crops(runs, panel)[test])
    points = []
    draws = defaultdict(list)
    for seed in image_train.SEEDS:
        z, u = ct.features(runs, panel, seed)
        altered, error = extract(runs, seed, imgs)
        inputs = panels((z[test, 0], u[test, 0]), *altered)
        for method in ct.PRIMARY:
            rec = channel_conditions.row(
                REPORT / panel / "points.csv", held="all", seed=seed, method=method
            )
            model = ct.fit(z[train], u[train], method)
            for label, pair in inputs.items():
                x = model.encode(*pair, float(rec["strength"]))
                sc = ct.pairs(x, np.ones((5, 5), bool))
                d = ct.measure(sc, weights, float(rec["cut"]), float(rec["strict"]))
                row = dict(zip(ct.MEASURES, d[:, 0], strict=True))
                if label == "clean":
                    channel_conditions.verify(rec, row)
                points.append(
                    {
                        "panel": panel,
                        "seed": seed,
                        "method": method,
                        "condition": label,
                        "max_relative_l2": error,
                        **row,
                    }
                )
                draws[method, label].append(d)
        print(panel, seed, flush=True)
    results = []
    for (method, label), sample in draws.items():
        results.append(
            {
                "panel": panel,
                "method": method,
                "condition": label,
                **ct.summary(np.mean(sample, axis=0)),
            }
        )
    gain = {
        k: np.mean(
            np.stack(draws["channel", k]) - np.stack(draws["matched", k]), axis=0
        )
        for k in inputs
    }
    for k, v in gain.items():
        results.append(
            {"panel": panel, "method": "gain", "condition": k, **ct.summary(v)}
        )
        if k != "clean":
            results.append(
                {
                    "panel": panel,
                    "method": "change_in_gain",
                    "condition": k,
                    **ct.summary(v - gain["clean"]),
                }
            )
    return points, results


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--runs", type=Path, default=Path("runs"))
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    torch.set_num_threads(2)
    args.out.mkdir(parents=True)
    for panel in ("fei", "muct"):
        points, results = evaluate(args.runs, panel)
        metric_study._save(args.out / f"{panel}_points.csv", points)
        metric_study._save(args.out / f"{panel}.csv", results)
