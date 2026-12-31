"""Compare diffusion gradients to one-hop controls with fixed checkpoint features."""

import argparse
import csv
from pathlib import Path
from statistics import mean

import torch
import torch.nn.functional as F

from ..artifacts import load_snapshot
from ..data import PKBatchSampler, _Folder
from ..experiments import resolve
from ..gradient_probe import freeze
from ..graph import log_affinity, powers, teacher_transition, transition
from ..long_study import SEEDS, config, trial
from ..losses import auxiliary, row_kl
from ..models import build_model
from .score import TRAINING


def frozen_batches(data, count):
    ds = _Folder(data / "train", 0, True, False, set(), set(), cache_rgb=True)
    if ds.fingerprint != TRAINING["train"]:
        raise ValueError("Wrong training data")
    torch.manual_seed(784)
    batches = []
    for indices in PKBatchSampler(ds.labels, 16, 8, count, seed=783):
        x, y = zip(*(ds[i] for i in indices), strict=True)
        batches.append((torch.stack(x), torch.tensor(y)))
    return batches


def run(args):
    batches = frozen_batches(args.data, args.count)
    print("Verified training images and selected common batches", flush=True)
    cfg = config(args.data)
    graphs = {m: trial(cfg, m, 42)["graph"] for m in ("A3", "A5v2", "A6", "A7")}
    graphs.update({m: resolve(cfg, m, 42)["graph"] for m in ("A1", "A2")})
    for seed in SEEDS:
        for method in ("warmup", "A0", "A3", "A5v2", "A6", "A7"):
            state = load_snapshot(args.root / method / f"seed-{seed}" / "last.pt")
            warm = method == "warmup"
            if (
                state["fingerprints"] != TRAINING
                or state["config"]["seed"] != seed
                or state["config"]["train"]["epochs"] != 77
                or state["epoch"] != (2 if warm else 77)
                or state["config"]["experiment"] != ("A0" if warm else method)
            ):
                raise ValueError("Unexpected data or checkpoint")
            net = build_model(state["config"]["model"], 1400)
            net.encoder.load_state_dict(state["encoder"])
            net.head.load_state_dict(state["head"])
            freeze(net).to(args.device)
            rows = [measure(net, x.to(args.device), y.to(args.device), graphs) for x, y in batches]
            yield {
                "method": method,
                "seed": seed,
                "epoch": state["epoch"],
                "batches": args.count,
                **{key: mean(r[key] for r in rows) for key in rows[0]},
            }
            print(f"Probed {method} seed {seed}", flush=True)
            del net, state


def controls(z, y):
    """Degree-only positive weighting and the exact A3 loss decomposition."""
    same = y[:, None] == y[None, :]
    off = same.clone().fill_diagonal_(False)
    if off.sum(1).min() < 2 or same.all():
        raise ValueError("Need at least three views per identity and two identities")
    kernel = log_affinity(z, 0.25)
    p = transition(kernel)
    q = p.masked_fill(~same, 0)
    m = q.sum(1)
    steps = (1, 2, 3, 4)
    student = powers(p, steps)
    killed = powers(q, steps)
    survival = torch.stack([killed[t].sum(1) for t in steps])
    endpoint = torch.stack([(student[t] * same).sum(1) for t in steps])
    scale = -2.5 * m.log().mean()
    mixing = -survival.log().mean() - scale
    returns = (survival.log() - endpoint.log()).mean()
    with torch.no_grad():
        degree = kernel.exp().masked_fill(~same, 0).sum(1)
        stationary = F.normalize(off * degree[None, :], p=1)
        teacher = powers(teacher_transition(kernel, same), steps)
        target = sum(F.normalize(teacher[t] * off, p=1) for t in (2, 3, 4)) / 3
        uniform = F.normalize(off.to(z.dtype), p=1)

        def tv(a, b):
            return (a - b).abs().sum(1).mean() / 2

        measurements = {
            "a7_tv_uniform": tv(target, uniform),
            "a7_tv_degree": tv(target, stationary),
            "a3_one_hop_x25": scale,
            "a3_heterogeneity": mixing,
            "a3_returns": returns,
        }
    return row_kl(p, stationary).mean(), mixing, returns, measurements


def measure(net, x, y, graphs):
    raw = net.encoder(x)
    z = raw.double()
    arc = F.cross_entropy(net.head(raw, y), y)
    degree, mixing, returns, metrics = controls(z, y)
    losses = {m: auxiliary(z, y, g)[0] for m, g in graphs.items()}
    losses.update(degree=degree, mixing=mixing, returns=returns)
    weight = net.encoder[-2].weight

    def grad(loss):
        return torch.autograd.grad(loss, weight, retain_graph=True)[0].flatten()

    a = grad(arc)
    gradients = {k: grad(v) for k, v in losses.items()}
    g = gradients
    beta = 0.05

    def mag(v):
        return v.norm().clamp_min(1e-24)

    def relative(delta, ref):
        return mag(delta) / mag(ref)

    for method, reference in (
        ("A3", "A2"),
        ("A5v2", "A3"),
        ("A6", "A3"),
        ("A7", "A1"),
        ("A7", "degree"),
    ):
        prefix = method + "_vs_" + reference
        first, second = g[method], g[reference]
        c = first.dot(second) / mag(second).square()
        residual = first - c * second
        metrics[prefix + "_scalar"] = c
        metrics[prefix + "_cos"] = first.dot(second) / (mag(first) * mag(second))
        metrics[prefix + "_residual"] = relative(residual, first)
        metrics[prefix + "_residual_total"] = relative(beta * residual, a + beta * first)
        metrics[prefix + "_delta_total"] = relative(beta * (first - second), a + beta * first)
    metrics.update(
        {
            "a3_analytic_residual": relative(g["A3"] - 2.5 * g["A2"], g["A3"]),
            "a3_mixing_over_a3": relative(g["mixing"], g["A3"]),
            "a3_returns_over_a3": relative(g["returns"], g["A3"]),
            "a3_reconstruction_error": relative(
                g["A3"] - 2.5 * g["A2"] - g["mixing"] - g["returns"], g["A3"]
            ),
            "a7_degree_error_over_tilt": relative(g["A7"] - g["degree"], g["A7"] - g["A1"]),
        }
    )
    scalars = torch.stack([v.detach().double() for v in metrics.values()]).cpu()
    if not scalars.isfinite().all():
        raise ValueError("Nonfinite diagnostic")
    return dict(zip(metrics, scalars.tolist(), strict=True))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path("runs/face-long/results"))
    parser.add_argument("--data", type=Path, default=Path("data/face-pilot-v1"))
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cuda")
    parser.add_argument("--count", type=int, default=16)
    args = parser.parse_args()
    if args.count < 1 or args.output.exists():
        parser.error("Use a positive batch count and a new output path")
    torch.backends.cudnn.deterministic = True
    torch.set_num_threads(2)
    rows = list(run(args))
    args.output.parent.mkdir(exist_ok=True, parents=True)
    with args.output.open("x", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


if __name__ == "__main__":
    main()
