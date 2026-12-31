"""Shared linear adaptation of authorized public benchmark features. In-memory only."""

import argparse
from copy import deepcopy
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from face.losses import auxiliary
from face.models import ArcFaceHead
from torch import nn

from .benchmark import cutoff, rates, write
from .cfp import load, unit

ARMS = ("A0", "A3", "A5v2", "switch", "front", "profile", "wrong", "joint")


def build(seed, device):
    torch.manual_seed(seed)
    model = nn.ModuleDict(
        {
            "map": nn.Linear(512, 512, bias=False),
            "head": ArcFaceHead(512, 100, 0.5, 64.0),
        }
    )
    nn.init.eye_(model["map"].weight)
    return model.to(device)


def optimizer(model):
    return torch.optim.SGD(model.parameters(), lr=0.01, momentum=0.9, foreach=False)


def objective(model, z, ids, arm):
    n = len(ids)
    lab = ids[:, None].expand(n, 8).reshape(-1)
    x = z[ids]
    h = model["map"](x[:, :8].flatten(0, 1))
    arc = F.cross_entropy(model["head"](h, lab), lab)
    if arm == "A0":
        return arc, arc.new_zeros(()), arc.new_zeros(())
    config = {"mode": "mass", "steps": [1, 2, 3, 4]}
    if arm == "A5v2":
        config.update(mode="align", conditional_multiplier=10)
    graph = auxiliary(h, lab, config)[0]
    extra = arc.new_zeros(())
    if arm == "joint":
        raw = model["map"](x[:, 10:12].flatten(0, 1))
        extra = F.cross_entropy(
            model["head"](raw, ids[:, None].expand(n, 2).reshape(-1)),
            ids[:, None].expand(n, 2).reshape(-1),
        )
    elif arm in ("front", "profile", "wrong"):
        ref = x[:, 8:10] if arm == "front" else x[:, 10:12]
        center = F.normalize(ref.mean(1))
        if arm == "wrong":
            center = center.roll(1, 0)
        extra = 1 - (F.normalize(h).reshape(n, 8, -1) * center[:, None]).sum(-1).mean()
    elif arm not in ("A5v2", "A3"):
        raise ValueError("Unknown arm")
    return arc, graph, extra


def step(model, opt, z, ids, arm):
    opt.zero_grad(set_to_none=True)
    a, g, e = objective(model, z, ids, arm)
    total = a + 0.05 * (g + e)
    total.backward()
    norm = nn.utils.clip_grad_norm_(model.parameters(), 5, foreach=False)
    opt.step()
    return torch.stack((a, g, e, total, norm)).detach()


def train_block(model, opt, z, batches, start, end, arm):
    values = []
    for epoch in range(start, end + 1):
        opt.param_groups[0]["lr"] = 0.01 if epoch <= 8 else 0.001
        kind = "A3" if arm == "switch" else arm
        out = torch.stack(
            [step(model, opt, z, b, kind) for b in batches[epoch - 1]]
        ).mean(0)
        values.append(out)
    v = torch.stack(values).cpu().numpy()
    if not np.isfinite(v).all():
        raise ArithmeticError("Nonfinite training")
    return [
        {
            "epoch": start + i,
            "arc": a,
            "graph": g,
            "extra": e,
            "total": t,
            "preclip": norm,
        }
        for i, (a, g, e, t, norm) in enumerate(v)
    ]


def fork(model, opt):
    clone = deepcopy(model)
    new = optimizer(clone)
    new.load_state_dict(deepcopy(opt.state_dict()))
    return clone, new


def batches(seed, device):
    rng = np.random.default_rng(seed)
    return torch.tensor(
        np.stack([rng.permutation(100)[:96].reshape(6, 16) for _ in range(12)]),
        device=device,
    )


def train(z, seed, device):
    x = torch.tensor(z[:100], dtype=torch.float32, device=device)
    groups = batches(seed, device)
    model = build(seed, device)
    opt = optimizer(model)
    prefix = train_block(model, opt, x, groups, 1, 2, "A0")
    checkpoint = None
    for arm in ARMS:
        if arm == "switch":
            if checkpoint is None:
                raise RuntimeError("Missing epoch 6 checkpoint")
            m, o, history = checkpoint
            start = 7
        else:
            m, o = fork(model, opt)
            history = prefix
            start = 3
        if arm == "A5v2":
            middle = prefix + train_block(m, o, x, groups, 3, 6, arm)
            checkpoint = (*fork(m, o), middle)
            history = middle
            start = 7
        logs = history + train_block(m, o, x, groups, start, 12, arm)
        w = m["map"].weight.detach().cpu().numpy().astype(float)
        yield arm, w, logs


def verify(z, device):
    rows = []
    for arm in ("A5v2", "profile", "joint"):

        def one(dev, arm=arm):
            m = build(42, dev)
            x = torch.tensor(z[:100], dtype=torch.float32, device=dev)
            v = step(m, optimizer(m), x, batches(42, dev)[0, 0], arm)
            return v.cpu().numpy(), m["map"].weight.detach().cpu().numpy()

        v, w = one(device)
        a, b = one("cpu")
        np.testing.assert_allclose(v, a, atol=5e-4, rtol=1e-4)
        np.testing.assert_allclose(w, b, atol=5e-6, rtol=1e-4)
        rows.append(
            {
                "arm": arm,
                "max_abs_log_diff": abs(v - a).max(),
                "max_abs_map_diff": abs(w - b).max(),
            }
        )
    return rows


def similarity(z, start):
    return z[:, start : start + 4].swapaxes(0, 1)[None, ...] @ z[:, :4].swapaxes(0, 1)[
        :, None
    ].swapaxes(-1, -2)


def evaluate(data, model, seed, arm, ref):
    out = []
    for role, start in (("profile", 10), ("frontal", 4)):
        a = similarity(data[100:304], start)
        b = similarity(data[304:], start)
        pos = b.diagonal(axis1=-2, axis2=-1)
        nearest = np.where(np.eye(b.shape[-1]), -np.inf, b).max(-1)
        for rule, source in (("transfer", a), ("roc", b)):
            limit = cutoff(source, 10000)
            accept = b > limit
            key = (role, rule)
            if arm == "frozen":
                ref[key] = pos > limit
            out.append(
                dict(
                    encoder=model,
                    seed=seed,
                    arm=arm,
                    role=role,
                    rule=rule,
                    threshold=limit,
                    margin=(pos - nearest).mean(),
                    **rates(accept, ref[key]),
                )
            )
    return out


def run(panel, device, seeds=(42, 43, 44)):
    logs, results, checks, shifts = [], [], [], []
    for model, data in panel.items():
        z = data.z
        checks.extend(dict(encoder=model, **row) for row in verify(z, device))
        ref = {}
        results.extend(evaluate(z, model, 0, "frozen", ref))
        for seed in seeds:
            maps = {}
            for arm, w, log in train(z, seed, device):
                logs.extend(
                    dict(encoder=model, seed=seed, arm=arm, **row) for row in log
                )
                maps[arm] = w
                results.extend(evaluate(unit(z @ w.T), model, seed, arm, ref))
            for arm, w in maps.items():
                shifts.append(
                    {
                        "encoder": model,
                        "seed": seed,
                        "arm": arm,
                        "fro_identity": np.linalg.norm(w - np.eye(512)),
                        "fro_A3": np.linalg.norm(w - maps["A3"]),
                        "fro_A5v2": np.linalg.norm(w - maps["A5v2"]),
                    }
                )
            print(model, seed, "done", flush=True)
    return {"train": logs, "scores": results, "parity": checks, "shifts": shifts}


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("cache", type=Path)
    p.add_argument("output", type=Path)
    p.add_argument("--device", choices=["cpu", "mps"], default="mps")
    args = p.parse_args()
    torch.set_num_threads(2)
    tables = run(load(args.cache), args.device)
    for key, rows in tables.items():
        write(args.output / (key + ".csv"), rows)
