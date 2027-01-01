"""Activate graph supervision or SupCon from a shared ArcFace epoch 30."""

import argparse
from pathlib import Path

import torch

from ..artifacts import inference_model, write_json
from ..long_study import config, trial
from . import image_extract, image_late, image_train

ARMS = ("A0", "U", "A5v2", "A3")
RUNTIME = ("fingerprints", "torch", "precision", "gpu", "cuda")


def recipe(data, arm, seed):
    if arm == "A3":
        return trial(config(data), arm, seed)
    if arm not in ARMS:
        raise ValueError("Unknown activation arm")
    return image_train.recipe(data, arm, seed)


def _fork(base, seed):
    fork = image_late._read(base / "fork", "resume.pt")
    epoch = image_train.FORK_EPOCH
    data = Path(fork["config"]["data"]["root"])
    if (
        fork["epoch"] != epoch
        or len(fork["history"]) != epoch
        or fork["config"] != recipe(data, "A0", seed)
        or fork["scheduler"]["last_epoch"] != epoch
        or not fork["optimizer"]["state"]
        or any(r["aux"] != 0 for r in fork["history"])
    ):
        raise ValueError("Invalid ArcFace starting point")
    return fork


def fit(data, base, seed, device, group="all"):
    """Two workers can share a seed once controls has published fork/history.json."""
    if group not in ("all", "controls", "graph"):
        raise ValueError("Unknown group")
    fixed = image_train.inputs(data, seed, device)
    prefix = base / "prefix/final.pt"
    fork = base / "fork/resume.pt"
    if group != "graph":
        cfg = recipe(data, "A0", seed)
        image_train.stage(prefix.parent, cfg, *fixed)
        image_train.stage(
            base / "A0", cfg, *fixed, prefix=prefix, save_fork=fork.parent
        )
        parent = _fork(base, seed)
        original = image_late._read(base / "A0")
        if (
            parent["prefix"] != image_train.sha(prefix)
            or original["history"][: image_train.FORK_EPOCH] != parent["history"]
        ):
            raise ValueError("ArcFace fork diverged before the switch")
        errors = image_late.replay(
            parent, original["history"][image_train.FORK_EPOCH], fixed[0], fixed[2]
        )
        write_json(base / "replay.json", errors)
        del original, parent
    else:
        _fork(base, seed)
    arms = {"controls": ("U",), "graph": ("A5v2", "A3"), "all": ARMS[1:]}
    for arm in arms[group]:
        image_train.stage(
            base / arm, recipe(data, arm, seed), *fixed, prefix=fork, fork_parent="A0"
        )


def verify(base, seed):
    """Authenticate all four trajectories against the retained ArcFace fork."""
    fork = _fork(base, seed)
    data = Path(fork["config"]["data"]["root"])
    digest = image_train.sha(base / "fork/resume.pt")
    models = {}
    for arm in ARMS:
        state = image_late._read(base / arm)
        image_extract._warmup(state, arm)
        expected = fork["prefix"] if arm == "A0" else digest
        if (
            state["config"] != recipe(data, arm, seed)
            or state["prefix"] != expected
            or state["history"][: image_train.FORK_EPOCH] != fork["history"]
            or any(state[k] != fork[k] for k in RUNTIME)
        ):
            raise ValueError(f"Invalid {arm} trajectory")
        models[arm] = inference_model(state)
    return models


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--data", type=Path, default=Path("data/face-pilot-v1"))
    parser.add_argument("--seed", type=int, choices=image_train.SEEDS, required=True)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--group", choices=("controls", "graph", "all"), default="all")
    args = parser.parse_args()
    fit(
        args.data,
        args.root / f"seed-{args.seed}",
        args.seed,
        torch.device(args.device),
        args.group,
    )
