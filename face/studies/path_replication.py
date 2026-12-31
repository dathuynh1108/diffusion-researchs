"""Replay path_audit using the historical A0 seeds 42 and 44 on the same RGB inputs."""

import argparse
import csv
import platform
from functools import partial
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import torch

from ..artifacts import inference_model, write_json
from ..long_study import config
from . import connectivity_data as data
from . import path_audit
from .connectivity import GAPS, TEMPERATURE, K
from .connectivity_eval import PANEL_SEED
from .positive_eval import _digest
from .score import TRAINING, check_config, checked_snapshot, read, require

ENDPOINTS = {
    42: "bcbdd6080f72b692cc6512fbac861944544a88343e29050745bada1780c9762a",
    44: "d965b82d1ec75f14c23bfcd2d072ae714496420dc10f1e7462e8265610e6a4cb",
}
RGB = {
    "views": "ba93801cf5e7d01b6117216c2207e7174b1ecd5d8b09633ab1c5284d6bfe925a",
    "external": "f516b6fea5de84df23e07757d0b80141840cdb7bca51cb1911d73d72da79b3b1",
}


def _panels(folder):
    ids, pixels = data.confirm._prior_inventory(
        folder / "face-pilot-v1", folder / "face-long-eval-v1"
    )
    external = data._external(folder / "face-confirm-v1", ids, pixels)
    require((len(ids), len(pixels)) == (5000, 80800), "Prior inventory mismatch")
    views = data._fresh(folder / "digiface1m" / "archives" / data.ARCHIVE, ids, pixels)
    require((len(ids), len(pixels)) == (7000, 120800), "Joint inventory mismatch")
    panels = {"views": views, "external": external}
    for name, panel in panels.items():
        require(panel.digest.hexdigest() == RGB[name], f"{name} order or content changed")
    return panels


def _model(root, seed):
    folder = root / "A0" / f"seed-{seed}"
    path = folder / "last.pt"
    require(_digest(path) == ENDPOINTS[seed], "Unexpected long A0 checkpoint")
    run = read(folder / "run.json")
    design = config(Path("data/face-pilot-v1"))
    design["data"]["root"] = run["config"]["data"]["root"]
    check_config(run, design, "A0", seed, path)
    prefix = root / "warmup" / folder.name
    marker = {"epochs": 2, "sha256": _digest(prefix / "last.pt")}
    require(marker == run["shared_arcface_prefix"] == read(prefix / "ready.json"), "Bad prefix")
    state = checked_snapshot(path, run, 77)
    require(
        state["scheduler"]["last_epoch"] == state["scheduler"]["T_max"] == 77, "Schedule mismatch"
    )
    return inference_model(state), run


def _load(root, *, seed, panels, device, records):
    """Generate embeddings from checked snapshots and RGB, without any file cache."""
    model, run = _model(root, seed)
    model.to(device)
    batch = run["config"]["eval"]["batch_size"]
    info = {
        "checkpoint_sha256": ENDPOINTS[seed],
        "training_runtime": {k: run[k] for k in ("device", "torch", "cuda", "python", "numpy")},
        "prefix": run["shared_arcface_prefix"],
        "batch_size": batch,
    }
    arrays = []
    for name, people, count in (("views", data.FRESH, 20), ("external", data.EXTERNAL, 8)):
        z, meta = data._encode(model, panels[name], people, count, device, batch)
        require(meta["ordered_rgb_sha256"] == RGB[name], "Changed inputs")
        info[name] = meta
        arrays.append(z)
    records[str(seed)] = info
    print(f"Verified and encoded seed {seed}", flush=True)
    return info, arrays


def replay(root, folder, output, device):
    if output.exists():
        raise FileExistsError(output)
    panels = _panels(folder)
    records, summaries = {}, {}
    scratch = Path("runs/face-review-v1")
    scratch.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=scratch) as tmp:
        for seed in ENDPOINTS:
            dest = Path(tmp) / str(seed)
            loader = partial(_load, seed=seed, panels=panels, device=device, records=records)
            path_audit.run(root, dest, loader=loader)
            with (dest / "summary.csv").open(encoding="utf-8") as src:
                summaries[seed] = rows = list(csv.DictReader(src))
            require(tuple(r["method"] for r in rows) == path_audit.METHODS, "Unexpected methods")
            with (dest / "rankings.csv").open(encoding="utf-8") as src:
                records[str(seed)]["nearest_triples"] = sum(
                    int(r["triples"])
                    for r in csv.DictReader(src)
                    if r["pool"] == "covered" and r["method"] == "cosine"
                )
    output.mkdir(parents=True, exist_ok=False)
    for seed, rows in summaries.items():
        path = output / f"seed{seed}.csv"
        path_audit._write(path, rows)
        records[str(seed)]["summary_sha256"] = _digest(path)
    write_json(
        output / "provenance.json",
        {
            "experiment": "A0",
            "epoch": 77,
            "training_fingerprints": TRAINING,
            "source_archive_sha256": data.ARCHIVE_SHA256,
            "external_split_fingerprints": data.confirm.CONFIRM_FINGERPRINTS,
            "sampling_seed": data.SEED,
            "unique_source_ids_checked": 7000,
            "unique_decoded_images_checked": 120800,
            "evaluation_runtime": {
                "device": torch.cuda.get_device_name() if device == "cuda" else "cpu",
                "python": platform.python_version(),
                "torch": str(torch.__version__),
                "cuda": torch.version.cuda,
                "numpy": np.__version__,
                "cudnn_allow_tf32": torch.backends.cudnn.allow_tf32 if device == "cuda" else None,
                "matmul_allow_tf32": torch.backends.cuda.matmul.allow_tf32
                if device == "cuda"
                else None,
            },
            "panel_seed": PANEL_SEED,
            "panels": path_audit.PANELS,
            "calibration_panels": path_audit.CALIBRATION,
            "k": K,
            "temperature": TEMPERATURE,
            "nearest_gap": GAPS[0],
            "seeds": records,
        },
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path("runs/face-long/results"))
    parser.add_argument("--folder", type=Path, default=Path("data"))
    parser.add_argument("--output", type=Path, default=Path("runs/face-review-v1/replication"))
    parser.add_argument("--device", choices=("cuda", "cpu"), default="cuda")
    torch.set_num_threads(2)
    replay(**vars(parser.parse_args()))


if __name__ == "__main__":
    main()
