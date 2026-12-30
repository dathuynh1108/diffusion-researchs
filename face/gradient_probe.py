"""Frozen training-batch gradients at the embedding and final encoder projection.

The A1 and A3 controls always use the same features as the probed intervention.
No classifier, encoder, optimizer or dataset is written by this command.
"""

import argparse
import csv
from pathlib import Path
from statistics import mean

import torch
import torch.nn.functional as F
from torch import nn

from .artifacts import load_snapshot
from .data import PKBatchSampler, _Folder
from .experiments import resolve
from .graph import log_affinity, powers, teacher_transition
from .long_study import config, trial
from .losses import auxiliary
from .models import build_model


def direct_target(z, y, graph):
    """The A7 target averaged over depths, after per-depth diagonal removal."""
    same = y[:, None] == y[None, :]
    log_k = log_affinity(z.double(), graph["epsilon"])
    t = teacher_transition(log_k, same)
    walks = powers(t, graph["steps"])
    target = torch.zeros_like(t)
    for step, weight in zip(graph["steps"], graph["weights"], strict=True):
        m = walks[step].clone().fill_diagonal_(0)
        if (m.sum(1) <= 0).any():
            raise ValueError("A7 requires valid non-self endpoints")
        target += weight * F.normalize(m, p=1)
    uniform = F.normalize(same.double().fill_diagonal_(0), p=1)
    return {
        "a7_uniform_tv": float((target - uniform).abs().sum(1).mean() / 2),
        "a7_effective_neighbors": float(torch.special.entr(target).sum(1).exp().mean()),
    }


def measure(net, images, labels, graphs, amp=False):
    """Probe isolated auxiliary gradients and differences of full loss gradients."""
    with torch.autocast(device_type=images.device.type, enabled=amp):
        z = net.encoder(images)
    base = F.cross_entropy(net.head(z, labels), labels)
    extra = {m: auxiliary(z, labels, g)[0] * g["beta"] for m, g in graphs.items()}
    scale = 1024 if amp else 1
    projection = net.encoder[-2].weight
    out = direct_target(z, labels, graphs["A7"])

    def grad(loss, variable):
        g = (
            torch.autograd.grad(loss * scale, variable, retain_graph=True)[0].flatten().float()
            / scale
        )
        if not torch.isfinite(g).all():
            raise ValueError("Nonfinite gradient")
        return g

    def cosine(x, y):
        return float(F.cosine_similarity(x, y, dim=0))

    arc = grad(base, z)
    v = {m: grad(g, z) for m, g in extra.items()}
    for name, g in v.items():
        out[name + "_over_arc"] = float(g.norm() / arc.norm())
        out[name + "_cos_arc"] = cosine(g, arc)
        out[name + "_cos_mass"] = cosine(g, v["A3"])
    out["A7_cos_supcon"] = cosine(v["A7"], v["A1"])
    out["A5v2_conditional_over_arc"] = float((v["A5v2"] - v["A3"]).norm() / arc.norm())
    for m, c in [("A5v2", "A3"), ("A6", "A3"), ("A7", "A1")]:
        a = grad(base + extra[m], projection)
        b = grad(base + extra[c], projection)
        out[m + "_vs_" + c + "_projection_relative"] = float((a - b).norm() / b.norm())
        out[m + "_vs_" + c + "_projection_equal"] = float((a == b).float().mean())
    return out


def freeze(net):
    net.requires_grad_(False).eval()
    net.encoder[-2].weight.requires_grad_(True)
    for layer in net.modules():
        if isinstance(layer, (nn.BatchNorm1d, nn.BatchNorm2d)):
            layer.running_mean = layer.running_var = None
    return net


def run(args):
    if args.batches <= 0:
        raise ValueError("Expected positive batch count")
    cfg = config(args.data)
    graphs = {m: trial(cfg, m, 42)["graph"] for m in ("A3", "A5v2", "A6", "A7")}
    graphs["A1"] = resolve(cfg, "A1", 42)["graph"]
    ds = _Folder(args.data / "train", 0, True, False, set(), set(), cache_rgb=True)
    torch.manual_seed(784)
    batches = []
    for indices in PKBatchSampler(ds.labels, 16, 8, args.batches, seed=783):
        x, y = zip(*(ds[i] for i in indices), strict=True)
        batches.append((torch.stack(x), torch.tensor(y)))
    for seed in (42, 43, 44):
        for method in ("warmup", "A0", "A3", "A5v2", "A6", "A7"):
            state = load_snapshot(args.root / method / f"seed-{seed}" / "last.pt")
            warm = method == "warmup"
            if (
                state["fingerprints"]["train"] != ds.fingerprint
                or state["config"]["seed"] != seed
                or state["epoch"] != (2 if warm else 77)
                or state["config"]["experiment"] != ("A0" if warm else method)
            ):
                raise ValueError("Unexpected data or checkpoint")
            net = build_model(state["config"]["model"], 1400)
            net.encoder.load_state_dict(state["encoder"])
            net.head.load_state_dict(state["head"])
            freeze(net).to(args.device)
            for amp in [False, True] if args.device == "cuda" else [False]:
                rows = [
                    measure(net, x.to(args.device), y.to(args.device), graphs, amp)
                    for x, y in batches
                ]
                yield {
                    "method": method,
                    "seed": seed,
                    "epoch": state["epoch"],
                    "amp": amp,
                    "batches": len(rows),
                    **{k: mean(r[k] for r in rows) for k in rows[0]},
                }
            print(f"Audited gradients on {method} seed {seed}", flush=True)
            del state, net


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path("runs/face-long/results"))
    parser.add_argument("--data", type=Path, default=Path("data/face-pilot-v1"))
    parser.add_argument(
        "--device",
        choices=["cuda", "cpu"],
        default="cuda" if torch.cuda.is_available() else "cpu",
    )
    parser.add_argument("--batches", type=int, default=16)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    args.output.parent.mkdir(exist_ok=True, parents=True)
    with args.output.open("x", encoding="utf-8", newline="") as f:
        for i, row in enumerate(run(args)):
            if i == 0:
                writer = csv.DictWriter(f, fieldnames=list(row))
                writer.writeheader()
            writer.writerow(row)
            f.flush()


if __name__ == "__main__":
    main()
