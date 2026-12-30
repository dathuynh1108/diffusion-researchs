"""Train a shared ArcFace warmup once per seed, then branch into matched trials."""

import argparse
import hashlib
import json
import os
import shutil
import time
from pathlib import Path

import torch

from .artifacts import load_snapshot, write_json
from .data import build_data
from .experiments import EXPERIMENTS, read_config, resolve
from .train import train


def make_prefix(cfg, directory, device, data):
    """Finish the ArcFace-only epochs, with the same LR schedule as a full run."""
    cut = cfg["graph"]["start_epoch"]
    if cfg["experiment"] != "A0" or not 0 < cut < cfg["train"]["epochs"]:
        raise ValueError("Need an A0 prefix and at least one post-warmup epoch")
    train(cfg, directory, device, data=data, end_epoch=cut)
    with (directory / "last.pt").open("rb") as f:
        digest = hashlib.file_digest(f, "sha256").hexdigest()
    write_json(directory / "ready.json", {"epochs": cut, "sha256": digest})


def branch(cfg, prefix, directory, device, data):
    """Preserve the optimizer, scheduler, head, encoder and AMP scaler at the fork."""
    info = json.loads((prefix / "ready.json").read_text(encoding="utf-8"))
    run = json.loads((prefix / "run.json").read_text(encoding="utf-8"))
    with (prefix / "last.pt").open("rb") as f:
        if hashlib.file_digest(f, "sha256").hexdigest() != info["sha256"]:
            raise ValueError("The shared checkpoint changed")
    state = load_snapshot(prefix / "last.pt")
    cut = cfg["graph"]["start_epoch"]
    original = state["config"]
    if (
        original != run["config"]
        or original["experiment"] != "A0"
        or original["graph"]["start_epoch"] != cut
        or state["epoch"] != cut
        or info["epochs"] != cut
        or state["best_eer"] is not None
        or any(original[k] != cfg[k] for k in ("train", "model", "data", "eval", "seed"))
    ):
        raise ValueError("Shared warmup does not match this trial")
    directory.mkdir(parents=True, exist_ok=False)
    for epoch in range(1, cut + 1):
        name = f"epoch-{epoch:04d}.json"
        shutil.copyfile(prefix / name, directory / name)
    run.update(config=cfg, shared_arcface_prefix=info)
    write_json(directory / "run.json", run)
    state["config"] = cfg
    train(cfg, directory, device, data=data, resume=state)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--worker", choices=EXPERIMENTS, required=True)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--seeds", type=int, nargs="+", default=[42, 43, 44])
    parser.add_argument("--set", action="append", default=[])
    args = parser.parse_args()
    if len(set(args.seeds)) != len(args.seeds) or not args.seeds:
        raise ValueError("Use distinct seeds")
    if int(os.getenv("WORLD_SIZE", "1")) != 1:
        raise ValueError("Launch independent single-GPU workers")
    device = torch.device("cuda:0")
    torch.cuda.set_device(device)
    torch.backends.cudnn.deterministic = True
    cfg = read_config(args.config, args.set)
    data = build_data(cfg["data"], cfg["data"]["seed"])
    index = list(EXPERIMENTS).index(args.worker)
    for i, seed in enumerate(args.seeds):
        if i % len(EXPERIMENTS) == index:
            folder = args.output / "warmup" / f"seed-{seed}"
            make_prefix(resolve(cfg, "A0", seed), folder, device, data)
    for seed in args.seeds:
        folder = args.output / "warmup" / f"seed-{seed}"
        deadline = time.monotonic() + 600
        while not (folder / "ready.json").is_file():
            if time.monotonic() > deadline:
                raise TimeoutError(f"Missing shared prefix for seed {seed}")
            time.sleep(1)
        dest = args.output / args.worker / f"seed-{seed}"
        branch(resolve(cfg, args.worker, seed), folder, dest, device, data)


if __name__ == "__main__":
    main()
