"""Compare loss gradients on shared, frozen A0 training embeddings at epoch 30.

Run with one CPU thread. All derivatives are with respect to the raw encoder
outputs. Auxiliary terms include the scheduled beta. No optimizer step is taken.
Pooled cosines and norms concatenate all sampled batches, counting occurrences.
"""

import argparse
import json
from pathlib import Path

import torch
from torch.nn import functional as F

from ..data import PKBatchSampler, _Folder
from ..experiments import coefficient, resolve
from ..long_study import config
from ..losses import auxiliary
from ..models import build_model
from . import image_fit_data, image_on, image_train, metric_study
from .prepare_eval import PILOT_FINGERPRINTS

BATCH_SEED = 7907
METHODS = ("A1", "A2", "A7")
PAIRS = (
    ("A1", "CE"),
    ("A2", "CE"),
    ("A7", "CE"),
    ("A7", "A1"),
    ("A7", "A2"),
    ("A7-A2", "CE"),
    ("A7-A2", "A2"),
    ("A7-A2", "A1-A2"),
    ("CE+A7", "CE+A2"),
    ("CE+A7", "CE+A1"),
)


def graphs(data, seed):
    cfg = config(data)
    return {name: resolve(cfg, name, seed)["graph"] for name in METHODS}


def frozen(root, seed, fingerprint):
    """Use the retained A0 fork, including its original classifier and RNG-free eval BN."""
    folder = root / f"seed-{seed}"
    fork = image_on._fork(folder, seed)
    # Independent links from the branch consuming the fork and the A0 prefix.
    child = json.loads((folder / "A3/history.json").read_text(encoding="utf-8"))
    if (
        fingerprint != PILOT_FINGERPRINTS["train"]
        or fork["fingerprints"]["train"] != fingerprint
        or fork["prefix"] != image_train.sha(folder / "prefix/final.pt")
        or child["prefix"] != image_train.sha(folder / "fork/resume.pt")
        or child["history"][: fork["epoch"]] != fork["history"]
    ):
        raise ValueError("Unexpected A0 fork or training fingerprint")
    cfg = fork["config"]
    model = build_model(cfg["model"], image_fit_data.OWNERS)
    model.encoder.load_state_dict(fork["encoder"], strict=True)
    model.head.load_state_dict(fork["head"], strict=True)
    norms = model.head.weight.detach().norm(dim=1)
    if not torch.isfinite(norms).all() or (norms == 0).any():
        raise ValueError("Invalid ArcFace weights")
    return model.requires_grad_(False).eval(), cfg["train"]


def gradients(raw, labels, classifier, settings, beta):
    """Each method sees the identical graph input and the original global class IDs."""
    z = raw.detach().float().requires_grad_(True)
    outputs = {"CE": F.cross_entropy(classifier(z, labels), labels)}
    for name in METHODS:
        loss, stats = auxiliary(z, labels, settings[name])
        if stats["valid_anchors"] != len(labels):
            raise ValueError("Expected a positive for every anchor")
        outputs[name] = beta * loss
    result = {}
    for name, value in outputs.items():
        (g,) = torch.autograd.grad(value, z)
        if not torch.isfinite(g).all():
            raise ArithmeticError("Nonfinite embedding gradient")
        result[name] = g.double()
    return result


def compare(left, right):
    """Conflicts count images with a negative gradient dot product, excluding zeros."""
    x = left.flatten(1)
    y = right.flatten(1)
    xx, yy = x.norm(dim=1), y.norm(dim=1)
    active = (xx > 0) & (yy > 0)
    if not active.any():
        raise ValueError("No nonzero gradient pairs")
    dot = (x * y).sum(1)
    nx, ny = xx.norm(), yy.norm()
    return {
        "left_l2": float(nx),
        "right_l2": float(ny),
        "norm_ratio": float(nx / ny),
        "difference_over_right": float((x - y).norm() / ny),
        "cosine": float(dot.sum() / (nx * ny)),
        "mean_image_cosine": float((dot[active] / (xx[active] * yy[active])).mean()),
        "active_images": int(active.sum()),
        "image_conflict_fraction": float((dot[active] < 0).double().mean()),
    }


def summary(samples, seed, beta):
    g = {name: torch.cat([b[name] for b in samples]) for name in ("CE", *METHODS)}
    for name in ("A1", "A7"):
        g[f"{name}-A2"] = g[name] - g["A2"]
    for name in METHODS:
        g[f"CE+{name}"] = g["CE"] + g[name]
    for left, right in PAIRS:
        yield {
            "seed": seed,
            "epoch": image_train.FORK_EPOCH,
            "batch_seed": BATCH_SEED,
            "batches": len(samples),
            "images": len(g["CE"]),
            "beta": beta,
            "left": left,
            "right": right,
            **compare(g[left], g[right]),
        }


def run(root, data, out, batches):
    if out.exists():
        raise FileExistsError(out)
    torch.set_num_threads(1)
    train = _Folder(data / "train", 0, True, False, set(), set())
    # Validate the original training flag and class-to-folder ordering before
    # disabling augmentation for deterministic inference on training images.
    image_fit_data._rows(train)
    train.flip = False
    rows, pooled = [], []
    for seed in image_train.SEEDS:
        model, cfg = frozen(root, seed, train.fingerprint)
        settings = graphs(data, seed)
        rates = {
            coefficient(g, image_train.FORK_EPOCH, i, cfg["batches_per_epoch"])
            for g in settings.values()
            for i in range(batches)
        }
        if rates != {0.05} or (cfg["p"], cfg["k"]) != (16, 8):
            raise ValueError("Expected the shared post-warmup PK recipe")
        (beta,) = rates
        sampler = PKBatchSampler(train.labels, cfg["p"], cfg["k"], batches, BATCH_SEED)
        samples = []
        for indices in sampler:
            images, labels = zip(*(train[i] for i in indices), strict=True)
            x = torch.stack(images).contiguous(memory_format=torch.channels_last)
            raw = model.encoder(x)
            samples.append(
                gradients(raw, torch.tensor(labels), model.head, settings, beta)
            )
        rows.extend(summary(samples, seed, beta))
        pooled.extend(samples)
        print(seed, len(samples), flush=True)
    rows.extend(summary(pooled, "all", beta))
    out.mkdir(parents=True)
    metric_study._save(out / "pairs.csv", rows)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path("runs/graph_on/on"))
    parser.add_argument("--data", type=Path, default=Path("data/face-pilot-v1"))
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--batches", type=int, default=8)
    run(**vars(parser.parse_args()))
