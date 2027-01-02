"""Rank of centered A0 channel means on nested validation subsets and fit panels."""

import argparse
import copy
import csv
import json
from pathlib import Path

import numpy as np
import torch

from . import channel_transfer as ct
from . import image_fit_data, image_train, metric_panel, metric_study, transfer_features

SIZES = (50, 69, 512, 513, 640)


def spectrum(u):
    """Use the same centering and rank tolerance as channel_constraint.constrained."""
    x = np.asarray(u, dtype=np.float64)
    centers = x.mean(1) - x.mean((0, 1))
    singular = np.linalg.svd(centers, compute_uv=False)
    tol = singular[0] * max(centers.shape) * np.finfo(singular.dtype).eps
    rank = int(np.count_nonzero(singular > tol))
    return {
        "identities": len(x),
        "width": x.shape[-1],
        "rank": rank,
        "nullity": x.shape[-1] - rank,
        "tolerance": tol,
        "sigma_max": singular[0],
        "sigma_min": singular[-1],
        "relative_min": singular[-1] / singular[0] if rank else 0.0,
        "sigma_min_retained": singular[rank - 1] if rank else 0.0,
    }


def _pixels(root):
    manifest = json.loads((root / "manifest.json").read_text(encoding="utf-8"))
    splits = manifest.pop("splits")
    if manifest != metric_panel._manifest():
        raise ValueError("Unexpected DigiFace part-5 manifest")
    val, record = metric_panel._split(
        root, "val", metric_panel._subjects()["val"], set(), set(), cache=True
    )
    if record != splits["val"]:
        raise ValueError("DigiFace validation record mismatch")
    count = SIZES[-1] * metric_panel.VIEWS
    return np.stack(val.cache[:count]).reshape(SIZES[-1], 10, 112, 112, 3)


def _cached(runs, panel, seed, reference, checkpoint):
    path = runs / f"quality/layers/{panel}-{seed}.npz"
    if reference["checkpoint"] != checkpoint or reference[
        "features"
    ] != image_train.sha(path):
        raise ValueError("Layer cache or A0 checkpoint mismatch")
    train, _, _ = ct.split(panel)
    with np.load(path, allow_pickle=False) as archive:
        return archive["u11"][train, 0]


@torch.inference_mode()
def run(runs, data, out):
    if out.exists():
        raise FileExistsError(out)
    device = torch.device("mps")
    with (transfer_features.REPORT / "audit.csv").open(encoding="utf-8") as f:
        references = {(r["panel"], int(r["seed"])): r for r in csv.DictReader(f)}
    pixels = _pixels(data)
    rows, checks = [], []
    for seed in image_train.SEEDS:
        source = runs / "graph_full/results" / f"seed-{seed}"
        cpu = image_fit_data._encoder(source, seed, "A0").eval()
        checkpoint = image_train.sha(source / "A0/final.pt")
        arrays = transfer_features._stream(
            copy.deepcopy(cpu).to(device), pixels, device
        )
        errors = transfer_features._cpu_replay(cpu, pixels, arrays)
        checks.append(
            dict(
                seed=seed,
                checkpoint=checkpoint,
                device=str(device),
                images=len(pixels) * 10,
                cpu_checked=8,
                **errors,
            )
        )
        for n in SIZES:
            rows.append(
                dict(panel="digiface_val", seed=seed, **spectrum(arrays["u11"][:n]))
            )
        for panel in ("muct", "fei"):
            u = _cached(runs, panel, seed, references[panel, seed], checkpoint)
            rows.append(dict(panel=panel, seed=seed, **spectrum(u)))
        print(
            seed,
            [(r["identities"], r["rank"]) for r in rows if r["seed"] == seed],
            flush=True,
        )
    out.mkdir(parents=True)
    metric_study._save(out / "rank.csv", rows)
    metric_study._save(out / "audit.csv", checks)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--runs", type=Path, default=Path("runs"))
    parser.add_argument("--data", type=Path, default=Path("data/face-metric"))
    parser.add_argument("--out", type=Path, required=True)
    torch.set_num_threads(2)
    run(**vars(parser.parse_args()))
