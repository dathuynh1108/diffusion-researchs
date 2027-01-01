"""Replay every part-5 image through the single-file seed-42 model."""

import argparse
import json
from pathlib import Path

import numpy as np
import torch

from ..artifacts import write_json
from ..reviews.teacher_study.analysis.compact_head import CompactHead
from . import image_train, image_verify, metric_panel
from .image_batches import Resident


def _counts(scores):
    npos = metric_panel.SIZES["test"] * 45
    nneg = metric_panel.SIZES["test"] * (metric_panel.SIZES["test"] - 1) * 50
    result = {"log_tar": float(scores["log_tar"][0])}
    for denom in (1000, 10000):
        result[f"tp_{denom}"] = round(float(scores[f"tar_{denom}"][0]) * npos)
        result[f"fa_{denom}"] = round(float(scores[f"far_{denom}"][0]) * nneg)
        result[f"roc_tp_{denom}"] = round(float(scores[f"roc_{denom}"][0]) * npos)
    return result


@torch.inference_mode()
def run(work, panel, out, device):
    if out.exists():
        raise FileExistsError(out)
    bundle = work / "export"
    record = json.loads((bundle / "audit.json").read_text(encoding="utf-8"))
    path = bundle / "arcface-graph128.pt"
    head_path = work / "output" / "fresh" / "heads" / "seed-42" / "graph.npz"
    if (
        image_train.sha(path) != record["model_sha256"]
        or image_train.sha(head_path) != record["head_sha256"]
    ):
        raise ValueError("Model or fitted projection changed")
    model = torch.jit.load(str(path), map_location="cpu").eval().to(device)
    head = CompactHead.load(head_path)
    splits = metric_panel.load_panel(panel)
    reference = []
    actual = []
    errors = {}
    with np.load(work / "fresh" / "seed-42.npz", allow_pickle=False) as arrays:
        for name in ("val", "test"):
            cached = head.encode(arrays[name])
            batches = Resident(splits[name], device).ordered(128)
            vectors = (
                torch.cat([model(rgb).cpu() for rgb, _ in batches])
                .numpy()
                .reshape(cached.shape)
            )
            error = float(np.linalg.norm(cached - vectors, axis=2).max())
            if not np.isfinite(error) or error > 1e-3:
                raise ValueError("Scripted verifier differs from the reference")
            errors[name] = {"images": len(splits[name]), "max_l2": error}
            reference.append(cached)
            actual.append(vectors)
            print(name, errors[name], flush=True)
    write_json(
        out,
        {
            "device": str(device),
            "seed": 42,
            "errors": errors,
            "reference": _counts(image_verify.summarize(*reference, reps=0)),
            "exported": _counts(image_verify.summarize(*actual, reps=0)),
        },
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("work", "panel", "out"):
        parser.add_argument("--" + key, type=Path, required=True)
    parser.add_argument("--device", type=torch.device, default="mps")
    torch.set_num_threads(2)
    run(**vars(parser.parse_args()))
