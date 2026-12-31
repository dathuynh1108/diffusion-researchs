"""Paired temporary SGD updates on the fixed training and development splits."""

import argparse
import copy
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from ..artifacts import write_json
from ..data import _Folder
from ..models import build_model
from .connectivity_eval import _write
from .positive_eval import _digest
from .score import TRAINING, checked_snapshot, read, require
from .transfer_select import selection
from .transfer_step import step

SNAPSHOTS = {
    2: (
        "face-positive77-v1/warmup",
        "e611fa3c038b5a2f77f6306717b22465777c86f776e20a17c40ab6930fd27559",
    ),
    30: (
        "face-full/results/A0",
        "445535793eb7f9d1631e31d06a782c48ee56a0392899645b0f5fc94575f57795",
    ),
    77: (
        "face-positive77-v1/A0",
        "902de0b95323b537b2e7b664baa90013ed661f538319b30b2deb166b7a6bde94",
    ),
}
METHODS = ("A0", "uniform", "hard", "centroid", "prototype", "h2", "h3", "h3_sym", "h4", "rewired")
SEED = 7513
EPISODES = 18


def dataset(root):
    ids, pixels = set(), set()
    train = _Folder(root / "train", 0, True, False, ids, pixels, cache_rgb=True)
    dev = _Folder(root / "val", 1400, False, False, ids, pixels, cache_rgb=True)
    require(
        {"train": train.fingerprint, "val": dev.fingerprint} == TRAINING,
        "Dataset fingerprint changed",
    )
    require(
        train.labels == np.repeat(np.arange(1400), 32).tolist()
        and dev.labels == np.repeat(np.arange(1400, 1700), 10).tolist(),
        "Wrong panel layout",
    )
    train.flip = False
    return train, dev


def episodes():
    rng = np.random.default_rng(SEED)
    train = rng.permutation(1400)[: 16 * EPISODES].reshape(-1, 16)
    dev = rng.permutation(300)[: 16 * EPISODES].reshape(-1, 16)
    for training, validation in zip(train, dev, strict=True):
        tx = 32 * training[:, None] + np.stack([rng.permutation(32) for _ in training])
        vx = 10 * validation[:, None] + np.stack([rng.permutation(10)[:8] for _ in validation])
        yield tx, vx


def load_stage(root, stage):
    relative, digest = SNAPSHOTS[stage]
    path = root / relative / "seed-43" / "last.pt"
    require(_digest(path) == digest, "Wrong seed or checkpoint")
    run = read(path.with_name("run.json"))
    require(
        run["fingerprints"] == TRAINING and run["config"]["experiment"] == "A0", "Wrong baseline"
    )
    return checked_snapshot(path, run, stage)


def restore(model, snapshot, device):
    # A fresh optimizer, including separate momentum storage even on CPU.
    model.zero_grad(set_to_none=True)
    model.encoder.load_state_dict(snapshot["encoder"])
    model.head.load_state_dict(snapshot["head"])
    opt = torch.optim.SGD(model.parameters(), lr=0.01)
    state = snapshot["optimizer"]
    opt.load_state_dict(copy.deepcopy(state) if torch.device(device).type == "cpu" else state)
    return opt


def images(ds, indices, device):
    return torch.stack([ds[i][0] for i in indices.ravel()]).to(device)


@torch.no_grad()
def embed(model, x):
    model.eval()
    return torch.cat([F.normalize(model.encoder(chunk), dim=1) for chunk in x.split(128)])


def hard_pairs(features):
    z = features.double()
    sim = z @ z.T
    same = torch.arange(len(z), device=z.device) // 8
    same = same[:, None] == same
    target = sim.masked_fill(~same, torch.inf).fill_diagonal_(torch.inf).argmin(1)
    negative = sim.masked_fill(same, -torch.inf).argmax(1)
    return target, negative


def margins(features, pairs):
    z = features.double()
    pos, neg = pairs
    return (z * (z[pos] - z[neg])).sum(dim=1)


def measure(model, sets, pairs):
    result = {}
    for name, x in sets.items():
        z = embed(model, x)
        result[name] = float(margins(z, pairs[name]).mean())
        result[name + "_remine"] = float(margins(z, hard_pairs(z)).mean())
    return result


def episode(model, snapshot, train, dev, indices, device, index):
    ti, vi = indices
    x = images(train, ti, device).reshape(16, 32, 3, 112, 112)
    labels = torch.as_tensor(np.repeat(ti[:, 0] // 32, 8), device=device)

    def flatten(z):
        return z.reshape(-1, 3, 112, 112)

    sets = {
        "endpoint": flatten(x[:, :8]),
        "withheld": flatten(x[:, 24:]),
        "development": images(dev, vi, device),
    }
    restore(model, snapshot, device)
    endpoints = embed(model, sets["endpoint"])
    support = embed(model, flatten(x[:, 8:24])).reshape(16, 16, -1)
    views = torch.cat((endpoints.reshape(16, 8, -1), support), dim=1)
    selected, stats = selection(views.cpu(), seed=SEED + index)
    require(set(selected) == set(METHODS) - {"A0"}, "Incomplete teachers")
    pairs = {key: hard_pairs(embed(model, img)) for key, img in sets.items()}
    rows = []
    for method in METHODS:
        opt = restore(model, snapshot, device)
        triples = None if method == "A0" else selected[method].to(device)
        diagnostic = step(model.train(), opt, sets["endpoint"], labels, triples, lr=0.01, ratio=0.1)
        del opt
        metrics = measure(model, sets, pairs)
        if method == "A0":
            anchor = metrics.copy()
        require(np.isfinite(list(metrics.values())).all(), "Non-finite scores")
        changes = {"delta_" + k: v - anchor[k] for k, v in metrics.items()}
        rows.append({"method": method, **diagnostic, **metrics, **changes})
    return rows, stats


def summary(records):
    rows = []
    rng = np.random.default_rng(1310)
    draws = rng.integers(EPISODES, size=(5000, EPISODES))
    for stage in SNAPSHOTS:
        table = {}
        for method in METHODS:
            group = [r for r in records if r["stage"] == stage and r["method"] == method]
            require([r["episode"] for r in group] == list(range(EPISODES)), "Missing episode")
            table[method] = {
                k: np.array([r[k] for r in group]) for k in group[0] if k.startswith("delta_")
            }
        for method, values in table.items():
            for control in ("A0", "hard", "centroid"):
                if method == control:
                    continue
                diff = values["delta_development"] - table[control]["delta_development"]
                lo, hi = np.quantile(diff[draws].mean(1), [0.025, 0.975])
                rows.append(
                    {
                        "stage": stage,
                        "method": method,
                        "control": control,
                        **{k: np.mean(v - table[control][k]) for k, v in values.items()},
                        "positive_episodes": int((diff > 0).sum()),
                        "dev_low": lo,
                        "dev_high": hi,
                    }
                )
    return rows


def run(root, folder, output, device):
    if output.exists():
        raise FileExistsError(output)
    torch.set_num_threads(2)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.manual_seed(SEED)
    train, dev = dataset(folder)
    rows, choices = [], []
    print("Checked original train and development fingerprints", flush=True)
    for stage in SNAPSHOTS:
        snapshot = load_stage(root, stage)
        net = build_model(snapshot["config"]["model"], 1400).to(device)
        for index, indices in enumerate(episodes()):
            out, stats = episode(net, snapshot, train, dev, indices, device, index)
            rows.extend({"stage": stage, "episode": index, **r} for r in out)
            choices.append({"stage": stage, "episode": index, **stats})
            if index % 3 == 2:
                print(f"Epoch {stage}, episodes {index + 1}/{EPISODES}", flush=True)
        del net, snapshot
    aggregated = summary(rows)
    output.mkdir(parents=True)
    _write(output / "updates.csv", rows)
    _write(output / "choices.csv", choices)
    _write(output / "transfer.csv", aggregated)
    write_json(
        output / "metadata.json",
        {
            "snapshots": {str(stage): digest for stage, (_, digest) in SNAPSHOTS.items()},
            "seed": SEED,
            "episodes": EPISODES,
            "lr": 0.01,
            "auxiliary_ratio": 0.1,
            "device": torch.cuda.get_device_name() if device == "cuda" else device,
            "torch": str(torch.__version__),
            "numpy": np.__version__,
            "tf32": False,
            "peak_allocated": torch.cuda.max_memory_allocated() if device == "cuda" else None,
            "splits": TRAINING,
        },
    )


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root", type=Path, default=Path("runs"))
    p.add_argument("--folder", type=Path, default=Path("data/face-pilot-v1"))
    p.add_argument("--output", type=Path, default=Path("runs/face-review-v1/transfer"))
    p.add_argument("--device", choices=("cuda", "cpu"), default="cuda")
    run(**vars(p.parse_args()))


if __name__ == "__main__":
    main()
