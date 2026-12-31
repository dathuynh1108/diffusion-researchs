"""Single-device matched 77-epoch positive weighting study on the DigiFace pilot."""

import argparse
import hashlib
import json
import platform
from copy import deepcopy
from pathlib import Path

import numpy as np
import torch

from .artifacts import load_snapshot
from .data import build_data
from .long_study import config
from .matched import branch, make_prefix
from .residual_study import variants
from .studies.score import TRAINING, read, require
from .train import train


def plans(data, seed):
    arms = variants(config(data), seed)
    for method, mode in (("Degree", "degree_residual"), ("Pooled", "pooled_positive")):
        cfg = deepcopy(arms["Cosine"])
        cfg["experiment"] = method
        cfg["graph"]["mode"] = mode
        arms[method] = cfg
    return arms


def check_prefix(directory, cfg, device=None):
    run = read(directory / "run.json")
    require(run["config"] == cfg and run["fingerprints"] == TRAINING, "Different prefix setup")
    if device is not None:
        # branch() copies the manifest from the prefix. When training more arms
        # in a new process, validate the actual runtime before that copy.
        runtime = {
            "device": torch.cuda.get_device_name(device) if device.type == "cuda" else "cpu",
            "amp_enabled": cfg["train"]["amp"] and device.type == "cuda",
            "world_size": 1,
            "torch": str(torch.__version__),
            "cuda": torch.version.cuda,
            "numpy": np.__version__,
            "python": platform.python_version(),
        }
        require(all(run[k] == v for k, v in runtime.items()), "Different training runtime")
    info = read(directory / "ready.json")
    with (directory / "last.pt").open("rb") as src:
        digest = hashlib.file_digest(src, "sha256").hexdigest()
    expected = {"epochs": cfg["graph"]["start_epoch"], "sha256": digest}
    require(info == expected, "Invalid prefix snapshot")
    return info


def run_arm(cfg, prefix, directory, device, data, marker):
    if not directory.exists():
        branch(cfg, prefix, directory, device, data)
        return
    run = read(directory / "run.json")
    require(run["shared_arcface_prefix"] == marker, "Arm was started from a different prefix")
    state = load_snapshot(directory / "last.pt")
    require(run["config"] == state["config"] == cfg, "Changed configuration")
    require(run["fingerprints"] == state["fingerprints"] == TRAINING, "Changed pilot")
    require(run["world_size"] == state["world_size"] == 1, "Expected a single device")
    require(run["amp_enabled"] == state["amp_enabled"] == (device.type == "cuda"), "AMP mismatch")
    epoch = state["epoch"]
    require(marker["epochs"] <= epoch <= cfg["train"]["epochs"], "Wrong checkpoint epoch")
    for i in range(1, epoch + 1):
        require(read(directory / f"epoch-{i:04}.json")["epoch"] == i, "Missing epoch record")
    if epoch < cfg["train"]["epochs"]:
        print(f"Resuming {cfg['experiment']} after epoch {epoch}", flush=True)
        train(cfg, directory, device, data=data, resume=state)
    else:
        print(f"Verified existing {cfg['experiment']} endpoint", flush=True)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--data", type=Path, default=Path("data/face-pilot-v1"))
    p.add_argument("--seed", type=int, default=43)
    p.add_argument("--arms", nargs="+", default=["A0", "Cosine", "Residual"])
    p.add_argument("--device", choices=("cpu", "cuda"), default="cuda")
    p.add_argument("--output", type=Path)
    p.add_argument("--continue-study", action="store_true")
    args = p.parse_args()
    design = plans(args.data, args.seed)
    if len(set(args.arms)) != len(args.arms) or not set(args.arms) <= design.keys():
        p.error(f"Choose distinct arms from {list(design)}")
    for name in args.arms:
        print(json.dumps({"arm": name, "seed": args.seed, "graph": design[name]["graph"]}))
    if args.output is None:
        return
    device = torch.device(args.device)
    torch.set_num_threads(2)
    torch.backends.cudnn.deterministic = True
    folder = f"seed-{args.seed}"
    prefix = args.output / "warmup" / folder
    if prefix.exists() and not args.continue_study:
        raise FileExistsError("Use --continue-study to reuse a verified prefix")
    baseline = design["A0"]
    data = build_data(baseline["data"], baseline["data"]["seed"])
    require({k: v.fingerprint for k, v in data.items()} == TRAINING, "Expected original pilot")
    if not prefix.exists():
        make_prefix(baseline, prefix, device, data)
    marker = check_prefix(prefix, baseline, device)
    for name in args.arms:
        run_arm(design[name], prefix, args.output / name / folder, device, data, marker)


if __name__ == "__main__":
    main()
