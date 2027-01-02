"""Replay seed-42 exports from aligned pixels. Direct ordered impostor counts."""

import argparse
from pathlib import Path

import numpy as np
import torch

from . import (
    channel_screen,
    image_train,
    metric_study,
    readout_check,
    transfer_features,
)
from .channel_conditions import row


def counts(x, cut):
    if (
        x.ndim != 3
        or x.shape[1] not in (4, 10)
        or not np.allclose(np.linalg.norm(x, axis=-1), 1, atol=1e-5, rtol=0)
    ):
        raise ValueError("Expected complete unit vectors in capture order")
    left, right = np.split(x, 2, axis=1)
    n = len(x)
    mask = ~np.eye(n, dtype=bool)
    impostors, positives = [], []
    by_view = []
    for i, a in enumerate(left.transpose(1, 0, 2)):
        for j, b in enumerate(right.transpose(1, 0, 2)):
            scores = a @ b.T
            neg, pos = scores[mask], scores.diagonal()
            impostors.append(neg)
            positives.append(pos)
            by_view.append(
                {
                    "first": i + 1,
                    "second": j + 1 + left.shape[1],
                    "neg_mean": neg.mean(),
                    "fmr": (neg > cut).mean(),
                    "tar": (pos > cut).mean(),
                }
            )
    neg = np.sort(np.concatenate(impostors))
    pos = np.concatenate(positives)
    above = len(neg) - np.searchsorted(neg, pos, side="left")
    area = np.clip(-3.0 - np.log10(np.maximum(above / len(neg), 1e-4)), 0, 1).mean()
    fa = int((neg > cut).sum())
    ta = int((pos > cut).sum())
    return {
        "negatives": len(neg),
        "positives": len(pos),
        "fa": fa,
        "ta": ta,
        "fmr": fa / len(neg),
        "tar": ta / len(pos),
        "log_tar": area,
        "neg_mean": neg.mean(),
        "neg_sd": neg.std(),
        "neg_p999": neg[-1 - len(neg) // 1000],
        "pos_mean": pos.mean(),
    }, by_view


@torch.inference_mode()
def infer(path, device, pixels):
    model = torch.jit.load(str(path), map_location="cpu").eval().to(device)
    rgb = pixels.reshape(-1, 112, 112, 3)
    batches = []
    for i in range(0, len(rgb), 64):
        x = torch.from_numpy(rgb[i : i + 64].copy()).float().permute(0, 3, 1, 2)
        values = model((x / 127.5 - 1).contiguous().to(device))
        batches.append(values.cpu().numpy())
    return np.concatenate(batches).reshape(*pixels.shape[:2], 512).astype(float)


def run(runs, out, device):
    if out.exists():
        raise FileExistsError(out)
    root = runs / "quality/readout-export"
    points = runs / "quality/readout-final/points.csv"
    external = readout_check.external_pixels(runs)
    summary, detail = [], []
    for panel in ("muct", "fei"):
        info = row(root / "audit.csv", panel=panel, seed=42)
        path = root / info["model"]
        if image_train.sha(path) != info["model_sha256"]:
            raise ValueError("Export digest mismatch")
        cut = float(info["cut"])
        _, val, test = channel_screen.screen(runs, panel)[0]
        pixels = transfer_features._crops(runs, panel)
        for target, images in (
            ("validation", pixels[val]),
            (panel, pixels[test]),
            ("pgu", external),
        ):
            metrics, by_view = counts(infer(path, device, images), cut)
            header = {
                "source": panel,
                "target": target,
                "seed": 42,
                "device": str(device),
                "cut": cut,
            }
            record = row(
                points,
                source=panel,
                target=panel if target == "validation" else target,
                seed=42,
                method="spatial",
            )
            expected = float(
                record["val_log_tar" if target == "validation" else "log_tar"]
            )
            summary.append(
                {
                    **header,
                    **metrics,
                    "delta_log_tar": metrics["log_tar"] - expected,
                    **{
                        f"delta_{key}": ""
                        if target == "validation"
                        else metrics[key] - float(record[key])
                        for key in ("fmr", "tar")
                    },
                }
            )
            if target == "pgu":
                detail.extend({**header, **item} for item in by_view)
            print(
                panel, target, metrics["fmr"], metrics["log_tar"] - expected, flush=True
            )
    out.mkdir(parents=True)
    metric_study._save(out / "replay.csv", summary)
    metric_study._save(out / "views.csv", detail)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--runs", type=Path, default=Path("runs"))
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--device", type=torch.device, default="mps")
    torch.set_num_threads(2)
    run(**vars(parser.parse_args()))
