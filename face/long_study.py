"""Train the longer ArcFace comparison on a shared filesystem, one worker per GPU."""

import argparse
import os
import time
from pathlib import Path

import torch

from .artifacts import write_json
from .data import build_data
from .experiments import read_config, resolve
from .matched import branch, make_prefix

SEEDS = (42, 43, 44)
METHODS = ("A0", "A6", "A7", "A3", "A5v2")
EPOCHS = 77
BATCHES = 150


def config(data_root: Path):
    return read_config(
        Path(__file__).parent / "configs" / "pilot.json",
        [
            f"data.root={data_root.resolve().as_posix()}",
            "data.cache_rgb=true",
            "train.workers=0",
            f"train.batches_per_epoch={BATCHES}",
            f"train.epochs={EPOCHS}",
        ],
    )


def trial(cfg, method, seed):
    if method not in METHODS:
        raise ValueError(f"Unknown long study method {method}")
    if method != "A5v2":
        return resolve(cfg, method, seed)
    result = resolve(cfg, "A5", seed)
    result["experiment"] = method
    result["graph"]["conditional_multiplier"] = 10.0
    return result


def claim(root: Path, worker: int, seeds=SEEDS):
    """Claim an available trial once. Only shared warmups gate the queue."""
    jobs = root / "claims"
    jobs.mkdir(parents=True, exist_ok=True)
    for seed in seeds:
        prefix = root / "warmup" / f"seed-{seed}"
        if not (prefix / "ready.json").is_file():
            continue
        for method in METHODS:
            try:
                file = (jobs / f"{method}-{seed}.txt").open("x", encoding="utf-8")
            except FileExistsError:
                continue
            with file:
                file.write(str(worker))
            return method, seed
    return None


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-root", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--worker", required=True, type=int)
    parser.add_argument("--workers", required=True, type=int)
    args = parser.parse_args()
    if not 0 <= args.worker < args.workers or int(os.getenv("WORLD_SIZE", "1")) != 1:
        raise ValueError("Launch independent workers with unique zero-based indices")
    device = torch.device("cuda:0")
    torch.cuda.set_device(device)
    torch.backends.cudnn.deterministic = True
    cfg = config(args.data_root)
    data = build_data(cfg["data"], cfg["data"]["seed"])
    root = args.output
    for index, seed in enumerate(SEEDS):
        if index % args.workers == args.worker:
            make_prefix(trial(cfg, "A0", seed), root / "warmup" / f"seed-{seed}", device, data)
    deadline = time.monotonic() + 900
    while True:
        job = claim(root, args.worker)
        if job is None:
            if all((root / "warmup" / f"seed-{s}" / "ready.json").is_file() for s in SEEDS):
                # Recheck after all ready markers are visible in case one just appeared.
                job = claim(root, args.worker)
                if job is None:
                    return
            elif time.monotonic() > deadline:
                raise TimeoutError("Missing shared ArcFace warmup")
            else:
                time.sleep(1)
                continue
        method, seed = job
        dest = root / method / f"seed-{seed}"
        branch(trial(cfg, method, seed), root / "warmup" / f"seed-{seed}", dest, device, data)
        write_json(root / "claims" / f"{method}-{seed}.done", {"worker": args.worker})


if __name__ == "__main__":
    main()
