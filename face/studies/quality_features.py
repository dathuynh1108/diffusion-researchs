"""Store pooled final A0 feature maps only after replaying every original embedding."""

import argparse
import csv
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import torch
from torch import nn

from ..prepare_digiface import ARCHIVE
from . import (
    balanced_extract,
    image_export,
    image_fit_data,
    image_five_panel,
    image_panel,
    image_train,
    metric_encode,
    metric_panel,
    metric_views,
)

DEFAULTS = ("five_val", "photo", "balanced_val")
STREAMS = (*DEFAULTS, "balanced_test", "part5_test", "five_test")


def _inputs(data, stream):
    archives = data / "digiface1m/archives"
    pilot = data / "face-pilot-v1"
    if stream == "photo":
        return metric_views.build(archives / ARCHIVE, pilot)
    panel, split = stream.split("_")
    if panel == "five":
        dataset = image_five_panel.load_panel(data / "face-five")[split]
        return np.stack(dataset.cache).reshape(-1, image_five_panel.VIEWS, 112, 112, 3)
    part5 = panel == "part5"
    return balanced_extract.build(
        archives / (metric_panel.ARCHIVE if part5 else image_panel.ARCHIVE),
        data / ("face-metric" if part5 else "face-return-eval"),
        pilot,
        part5=part5,
    )[split]


def _reference(runs, stream, seed):
    file = f"seed-{seed}.npz"
    if stream == "photo":
        return runs / "metric/photo" / file, "photo"
    panel, split = stream.split("_")
    if panel == "five":
        return runs / "graph_on/five" / f"seed-{seed}/A0.npz", split
    return runs / "multiview" / panel / file, split


@torch.inference_mode()
def _extract(model, pixels, device):
    encoder = model.encoder
    if not isinstance(encoder[-3], nn.Flatten) or not isinstance(
        encoder[-4], nn.BatchNorm2d
    ):
        raise TypeError("Expected the final A0 spatial BN before Flatten")
    pooled = []

    def capture(module, inputs):
        x = inputs[0]
        if x.shape[1:] != (512, 7, 7) or x.dtype != torch.float32:
            raise ValueError("Expected FP32 512 x 7 x 7 features")
        pooled.append(x.mean(dim=(2, 3)).cpu().numpy())

    with encoder[-3].register_forward_pre_hook(capture):
        replay = metric_encode._encode(model, pixels, device)
    features = np.concatenate(pooled).reshape(replay.shape)
    if not np.isfinite(features).all():
        raise ValueError("Invalid pooled features")
    return features, replay


def _compare(reference, replay):
    image_export._checked(reference, replay.shape)
    a, b = reference.astype(np.float64), replay.astype(np.float64)
    delta = a - b
    errors = {
        "max_abs": float(np.abs(delta).max()),
        "max_l2": float(np.linalg.norm(delta, axis=-1).max()),
    }
    # The five-view references were extracted with CUDA. Use the existing
    # image_export vector tolerances across backends.
    if errors["max_abs"] > 2e-3 or errors["max_l2"] > 1e-2:
        raise ValueError("A0 replay mismatch")
    return errors


def _save(folder, features, row):
    folder.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=folder) as tmp:
        path = Path(tmp) / f"seed-{row['seed']}.npy"
        np.save(path, features, allow_pickle=False)
        row["pooled"] = image_train.sha(path)
        (folder / path.name).hardlink_to(path)
    with (folder / "audit.csv").open("a", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(row), lineterminator="\n")
        if f.tell() == 0:
            writer.writeheader()
        writer.writerow(row)


def run(data, runs, out, device, streams=DEFAULTS, seeds=(42, 43)):
    if len(set(seeds)) != len(seeds) or len(set(streams)) != len(streams):
        raise ValueError("Duplicate stream or seed")
    for seed in seeds:
        for stream in streams:
            target = out / stream / f"seed-{seed}.npy"
            if target.exists():
                raise FileExistsError(target)
    with ThreadPoolExecutor(max_workers=1) as pool:
        inputs = {stream: pool.submit(_inputs, data, stream) for stream in streams}
        for seed in seeds:
            folder = runs / "graph_full/results" / f"seed-{seed}"
            model = image_fit_data._encoder(folder, seed, "A0").eval().to(device)
            checkpoint = image_train.sha(folder / "A0/final.pt")
            for stream in streams:
                features, replay = _extract(model, inputs[stream].result(), device)
                source, key = _reference(runs, stream, seed)
                with np.load(source, allow_pickle=False) as cache:
                    errors = _compare(cache[key], replay)
                row = dict(
                    seed=seed,
                    stream=stream,
                    images=features.size // 512,
                    checkpoint=checkpoint,
                    reference=image_train.sha(source),
                    **errors,
                )
                _save(out / stream, features, row)
                print(seed, stream, errors, flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=Path("data"))
    parser.add_argument("--runs", type=Path, default=Path("runs"))
    parser.add_argument("--out", type=Path, default=Path("runs/quality/features"))
    parser.add_argument("--streams", nargs="+", choices=STREAMS, default=DEFAULTS)
    parser.add_argument(
        "--seeds", nargs="+", type=int, choices=image_train.SEEDS, default=(42, 43)
    )
    parser.add_argument("--device", type=torch.device, default="mps")
    torch.set_num_threads(2)
    run(**vars(parser.parse_args()))


if __name__ == "__main__":
    main()
