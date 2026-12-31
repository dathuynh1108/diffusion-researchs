"""Matched 30-epoch screen of residual multi-hop and cosine-only positive weights."""

import argparse
import json
from copy import deepcopy
from pathlib import Path

import torch

from .data import build_data
from .experiments import resolve
from .long_study import config as long_config
from .matched import branch, make_prefix
from .studies.score import TRAINING


def config(data: Path):
    base = long_config(data)
    base["train"]["epochs"] = 30
    return base


def variants(base, seed):
    plans = {"A0": resolve(base, "A0", seed)}
    direct = resolve(base, "A7", seed)
    if base["train"]["k"] < 3:
        raise ValueError("Need two other positives per anchor")
    for name, mode in [("Residual", "residual"), ("Cosine", "cosine_residual")]:
        cfg = deepcopy(direct)
        cfg["experiment"] = name
        # Convert the historical 0.05 logit-space coefficient to cosine units.
        cfg["graph"].update(mode=mode, beta=2 * base["graph"]["beta"] / base["graph"]["epsilon"])
        if name == "Cosine":
            cfg["graph"].update(steps=[1], weights=[1.0])
        plans[name] = cfg
    return plans


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=Path("data/face-pilot-v1"))
    parser.add_argument("--output", type=Path)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--device", choices=["cuda", "cpu"], default="cuda")
    args = parser.parse_args()
    base = config(args.data)
    arms = variants(base, args.seed)
    print(json.dumps({name: cfg["graph"] for name, cfg in arms.items()}), flush=True)
    if args.output is None:
        return
    root = args.output
    root.mkdir(parents=True, exist_ok=False)
    device = torch.device(args.device)
    torch.backends.cudnn.deterministic = True
    torch.set_num_threads(2)
    print("Loading train and validation images", flush=True)
    data = build_data(base["data"], base["data"]["seed"])
    if {k: v.fingerprint for k, v in data.items()} != TRAINING:
        raise ValueError("Expected the original DigiFace pilot train and validation fingerprints")
    folder = f"seed-{args.seed}"
    prefix = root / "warmup" / folder
    make_prefix(arms["A0"], prefix, device, data)
    for m in ("Residual", "A0", "Cosine"):
        branch(arms[m], prefix, root / m / folder, device, data)


if __name__ == "__main__":
    main()
