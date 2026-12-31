"""Plan or run a matched early-diffusion study. No test split is opened."""

import argparse
import json
import math
from copy import deepcopy
from pathlib import Path

import torch

from .data import build_data
from .experiments import coefficient
from .long_study import config, trial
from .matched import branch, make_prefix


def exposure(cfg, *, lr_weighted=False):
    """Sum scheduled beta or LR × beta across attempted steps."""
    t = cfg["train"]
    n = t["batches_per_epoch"]
    epochs = t["epochs"]

    def epoch_weight(e):
        # train.py steps CosineAnnealingLR after each epoch, with eta_min=0.
        return t["lr"] * (1 + math.cos(math.pi * e / epochs)) / 2 if lr_weighted else 1.0

    return math.fsum(
        epoch_weight(e) * math.fsum(coefficient(cfg["graph"], e, b, n) for b in range(n))
        for e in range(epochs)
    )


def variants(base, seed, *, match_lr=False):
    """Use A3 as the mass-only control for the hard-teacher recipe."""
    plans = {}
    for m in ("A0", "A3", "A5v2"):
        fixed = trial(base, m, seed)
        fixed["trace_geometry"] = True
        plans[m] = fixed
        if m == "A0":
            continue
        early = deepcopy(fixed)
        early["experiment"] = m + "-early"
        early["graph"].update(decay_start_epoch=10, decay_end_epoch=30)
        plans[early["experiment"]] = early
    weak = deepcopy(plans["A5v2"])
    weak["experiment"] = "A5v2-weak"
    weak["graph"]["beta"] *= exposure(plans["A5v2-early"]) / exposure(weak)
    plans[weak["experiment"]] = weak
    if match_lr:
        matched = deepcopy(plans["A5v2"])
        matched["experiment"] = "A5v2-lr-matched"
        target = exposure(plans["A5v2-early"], lr_weighted=True)
        matched["graph"]["beta"] *= target / exposure(matched, lr_weighted=True)
        plans[matched["experiment"]] = matched
    return plans


def design(base, seed, *, match_lr=False):
    for label, cfg in variants(base, seed, match_lr=match_lr).items():
        batches = cfg["train"]["batches_per_epoch"]
        row = {
            "arm": label,
            "seed": seed,
            "peak_beta": cfg["graph"]["beta"],
            "beta_sum": exposure(cfg),
            "epochs_with_auxiliary": sum(
                coefficient(cfg["graph"], e, batches - 1, batches) > 0
                for e in range(cfg["train"]["epochs"])
            ),
        }
        if match_lr:
            row["lr_beta_sum"] = exposure(cfg, lr_weighted=True)
        yield row


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--data-root", type=Path, default=Path("data/face-pilot-v1"))
    p.add_argument("--seeds", type=int, nargs="+", default=[42, 43, 44])
    p.add_argument(
        "--match-lr",
        action="store_true",
        help="Add an A5v2 control matching the early arm's sum of LR × beta.",
    )
    p.add_argument(
        "--output",
        type=Path,
        help="Start training in this new directory. Omit for a dry run.",
    )
    p.add_argument("--device", choices=["cuda", "cpu"], default="cuda")
    args = p.parse_args()
    cfg = config(args.data_root)
    if len(set(args.seeds)) != len(args.seeds):
        p.error("Use distinct seeds")
    rows = [row for s in args.seeds for row in design(cfg, s, match_lr=args.match_lr)]
    print(json.dumps(rows, indent=2))
    if args.output is None:
        return
    if args.output.exists():
        raise FileExistsError("Use a fresh root. Resume incomplete branches individually.")
    device = torch.device(args.device)
    torch.backends.cudnn.deterministic = True
    data = build_data(cfg["data"], cfg["data"]["seed"])
    if len(data["val"]) != 3000 or len(data["train"]) != 44800:
        raise ValueError("Expected the DigiFace pilot split")
    args.output.mkdir(parents=True, exist_ok=False)
    for seed in args.seeds:
        arms = variants(cfg, seed, match_lr=args.match_lr)
        folder = f"seed-{seed}"
        prefix = args.output / "warmup" / folder
        make_prefix(arms["A0"], prefix, device, data)
        for label, arm in arms.items():
            branch(arm, prefix, args.output / label / folder, device, data)


if __name__ == "__main__":
    main()
