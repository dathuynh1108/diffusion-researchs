"""Switch off conditional KL or all graph supervision after A5v2 epoch 30."""

import argparse
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import torch

from ..artifacts import inference_model, load_snapshot, write_json
from ..long_study import config, trial
from . import image_extract, image_panel
from . import image_train as train

SWITCHES = ("A3", "A0")
TIMING = {"seconds", "images_sec", "peak_bytes"}


def _read(folder, name="final.pt"):
    state = load_snapshot(folder / name)
    record = json.loads((folder / "history.json").read_text(encoding="utf-8"))
    if any(record.get(k) != state[k] for k in ("config", "history", "prefix")):
        raise ValueError("Saved history disagrees with checkpoint")
    return state


def _fork(primary, base, seed):
    """Check that the shared prefix belongs to this seed's full A5v2 trajectory."""
    file = base / "fork/resume.pt"
    checkpoint = _read(base / "fork", file.name)
    done = json.loads((primary / "done.json").read_text(encoding="utf-8"))
    if (
        set(done) != set(train.ARMS)
        or train.sha(primary / "A5v2/final.pt") != done["A5v2"]
    ):
        raise ValueError("Incomplete primary or wrong parent")
    parent = _read(primary / "A5v2")
    image_extract._warmup(parent, "A5v2")
    root = Path(parent["config"]["data"]["root"])
    if (
        parent["config"] != train.recipe(root, "A5v2", seed)
        or parent["prefix"] != train.sha(primary / "prefix/final.pt")
        or checkpoint["epoch"] != train.FORK_EPOCH
        or checkpoint["scheduler"]["last_epoch"] != train.FORK_EPOCH
        or not checkpoint["optimizer"]["state"]
        or checkpoint["history"] != parent["history"][: train.FORK_EPOCH]
        or any(
            checkpoint[k] != parent[k]
            for k in (
                "config",
                "prefix",
                "fingerprints",
                "torch",
                "precision",
                "gpu",
                "cuda",
            )
        )
    ):
        raise ValueError("Wrong A5v2 fork")
    return checkpoint, parent["history"][train.FORK_EPOCH]


def replay(checkpoint, expected, train_data, sampler):
    """Measure restart agreement before either intervention, excluding resource use."""
    cfg = checkpoint["config"]
    model = train.setup(cfg, len(sampler.groups), train_data.images.device, checkpoint)
    actual = train.epoch_step(model, train_data, sampler, cfg, checkpoint["epoch"])
    if actual.keys() != expected.keys():
        raise ValueError("Different replay probes")
    return {k: abs(actual[k] - expected[k]) for k in actual if k not in TIMING}


def verify(primary, base, seed):
    """Return both switched encoders after verifying their complete local chains."""
    parent, _ = _fork(primary, base, seed)
    root = Path(parent["config"]["data"]["root"])
    fork_hash = train.sha(base / "fork/resume.pt")
    done = json.loads((base / "done.json").read_text(encoding="utf-8"))
    if set(done) != set(SWITCHES):
        raise ValueError("Incomplete late branches")
    models = {}
    for name in SWITCHES:
        if train.sha(base / name / "final.pt") != done[name]:
            raise ValueError("Wrong switch checkpoint")
        state = _read(base / name)
        image_extract._warmup(state, name)
        if (
            state["config"] != trial(config(root), name, seed)
            or state["prefix"] != fork_hash
            or state["history"][: train.FORK_EPOCH] != parent["history"]
            or any(
                state[k] != parent[k]
                for k in ("fingerprints", "torch", "precision", "gpu", "cuda")
            )
        ):
            raise ValueError("Mismatched late trajectory")
        models[name] = inference_model(state)
    return models


def fit(data, primary, base, seed, device):
    checkpoint, expected = _fork(primary, base, seed)
    fixed = train.inputs(data, seed, device)
    error = replay(checkpoint, expected, fixed[0], fixed[2])
    write_json(base / "replay.json", error)
    print("Epoch 31 maximum absolute error", max(error.values()), flush=True)
    del checkpoint
    for name in SWITCHES:
        train.stage(
            base / name,
            trial(config(data), name, seed),
            *fixed,
            prefix=base / "fork/resume.pt",
            from_a5=True,
        )
    write_json(
        base / "done.json",
        {name: train.sha(base / name / "final.pt") for name in SWITCHES},
    )


@torch.inference_mode()
def extract(primary, base, seed, panel, out, device):
    models = verify(primary, base, seed)
    splits = {
        k: train.Resident(v, device) for k, v in image_panel.load_panel(panel).items()
    }
    out.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=out) as tmp:
        for name, model in models.items():
            model.to(device)
            arrays = {k: image_extract._vectors(model, v) for k, v in splits.items()}
            np.savez(Path(tmp) / f"{name}.npz", **arrays)
        Path(tmp).rename(out / base.name)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for flag in ("data", "root", "late", "panel", "out"):
        parser.add_argument("--" + flag, type=Path, required=True)
    parser.add_argument("--seed", type=int, required=True, choices=train.SEEDS)
    parser.add_argument("--device", default="cuda:0")
    args = parser.parse_args()
    folder = f"seed-{args.seed}"
    primary, base = args.root / folder, args.late / folder
    device = torch.device(args.device)
    if (args.out / folder).exists():
        raise FileExistsError("Already extracted this seed")
    if not (base / "done.json").exists():
        fit(args.data, primary, base, args.seed, device)
    extract(primary, base, args.seed, args.panel, args.out, device)
    print(f"Completed both switches for {folder}.")
