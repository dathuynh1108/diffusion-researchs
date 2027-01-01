"""Replay original A0 before flipping columns. Validation cache only."""

import argparse
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import torch

from . import (
    image_fit_data,
    image_train,
    metric_encode,
    metric_study,
    quality_alignment,
    quality_features,
    quality_mirror,
)


def extract(seed, stream, images, runs, device):
    if not images.shape == (
        (1000, 8, 112, 112, 3) if stream == "balanced_val" else (2000, 5, 112, 112, 3)
    ):
        raise ValueError("Image inventory mismatch")
    folder = runs / "graph_full/results" / f"seed-{seed}"
    model = image_fit_data._encoder(folder, seed, "A0").eval().to(device)
    path, key = quality_features._reference(runs, stream, seed)
    if key != "val":
        raise ValueError("Expected validation data")
    with np.load(path, allow_pickle=False) as data:
        z = metric_encode._encode(model, images, device)
        errors = quality_features._compare(data[key], z)
    flipped = metric_encode._encode(
        model, np.ascontiguousarray(images[:, :, :, ::-1, :]), device
    )
    dest = runs / "quality/flip" / f"{stream}-{seed}.npz"
    with dest.open("xb") as f:
        np.savez(f, raw=z, flip=flipped)
    print(stream, seed, errors, flush=True)
    return dict(
        seed=seed,
        stream=stream,
        images=z.size // 512,
        checkpoint=image_train.sha(folder / "A0/final.pt"),
        reference=image_train.sha(path),
        **errors,
    )


@torch.inference_mode()
def prepare(data, runs, device):
    out = runs / "quality/flip"
    out.mkdir(parents=True)
    torch.set_num_threads(2)
    streams = ("five_val", "balanced_val")
    with ThreadPoolExecutor(1) as pool:
        pending = {s: pool.submit(quality_features._inputs, data, s) for s in streams}
        rows = [
            extract(i, s, pending[s].result(), runs, device)
            for s in streams
            for i in (42, 43)
        ]
    metric_study._save(out / "audit.csv", rows)


def screen(runs, out):
    rows = []
    for seed in (42, 43):
        u = quality_mirror.axis(runs, seed)
        for stream in ("five_val", "balanced_val"):
            with np.load(
                runs / f"quality/flip/{stream}-{seed}.npz", allow_pickle=False
            ) as src:
                d, r = quality_mirror.geometry(src["raw"], src["flip"])
            for m in (1, 0.5):
                for p in (0, 1, 2):
                    z = quality_mirror.lift(d, m * r**p, u)
                    rows.append(
                        {
                            "seed": seed,
                            "stream": stream,
                            "m": m,
                            "p": p,
                            "r_mean": r.mean(),
                            "axis_rms": np.sqrt(np.mean((d @ u) ** 2)),
                            **quality_alignment._rates(z),
                        }
                    )
    out.parent.mkdir(parents=True, exist_ok=True)
    metric_study._save(out, rows)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--runs", type=Path, required=True)
    parser.add_argument(
        "--data", type=Path, help="Extract validation images before scoring"
    )
    parser.add_argument("--device", default="mps")
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    if args.data:
        prepare(args.data, args.runs, args.device)
    screen(args.runs, args.out)
