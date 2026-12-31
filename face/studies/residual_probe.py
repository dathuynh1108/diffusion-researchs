"""Diagnose positive weights and clipped parameter gradients without optimizer updates."""

import argparse
import csv
from pathlib import Path

import torch
import torch.nn.functional as F

from ..data import PKBatchSampler, _Folder
from ..losses import auxiliary
from ..models import build_model
from ..residual_study import config, variants
from .residual_eval import checkpoints
from .score import TRAINING, checked_snapshot, read, require


@torch.no_grad()
def rules(cos):
    """Reference implementation on separate 8 × 8 matrices, one per identity."""
    eye = torch.eye(8, dtype=torch.bool, device=cos.device)
    kernel = (cos * 8).exp().masked_fill(eye, 0)
    degrees = kernel.sum(-1, keepdim=True)
    one = kernel / degrees
    stationary = degrees.transpose(1, 2).expand_as(one).masked_fill(eye, 0)
    degree = F.normalize(stationary, p=1, dim=-1)
    uniform = (~eye).to(one) / 7
    walk, direct = one, torch.zeros_like(one)
    for _ in range(3):
        walk = walk @ one
        direct += F.normalize(walk.masked_fill(eye, 0), p=1, dim=-1) / 3

    def weights(target):
        w = target - one
        w = torch.where(w > 1e-7, w, 0)
        w = w + w.transpose(1, 2)
        return w / w.sum().clamp_min(1e-12)

    result = {"Residual": weights(direct), "Cosine": weights(uniform), "Degree": weights(degree)}
    # Use exactly the Residual mass of each identity and Cosine's conditional
    # pair distribution. If an identity has zero Cosine mass, retain Residual.
    r, c = result["Residual"], result["Cosine"]
    rc, cc = (w.sum((1, 2), keepdim=True) for w in (r, c))
    result["Matched"] = torch.where(cc > 0, c * rc / cc.clamp_min(1e-12), r)
    return result


@torch.no_grad()
def edge_summary(weights, blocks, cos):
    cross = blocks[:, :, None] != blocks[:, None, :]
    r, c = weights["Residual"], weights["Cosine"]
    out = {"uniform_across": cross.sum() / (56 * len(blocks))}
    off_diag = ~torch.eye(8, device=cos.device, dtype=torch.bool)
    mean_cos = cos[:, off_diag].mean(1)
    hardest = mean_cos.argsort()[: len(blocks) // 4]
    out["uniform_cos"] = mean_cos.mean()
    for name, w in weights.items():
        require(w.sum() > 0, f"Cannot compare empty {name} weights")
        out[name + "_across"] = (w * cross).sum()
        out[name + "_tv"] = (w - r).abs().sum() / 2
        out[name + "_cos"] = (cos * w).sum()
        out[name + "_hardest_share"] = w[hardest].sum()
        out[name + "_unordered_ess"] = 0.5 / w.square().sum().clamp_min(1e-12)
    out["identity_tv"] = (r - c).sum((1, 2)).abs().sum() / 2
    out["fallback_ids"] = (c.sum((1, 2)) == 0).sum()
    return out


def gradient_summary(grads, beta):
    """Compare the concatenated parameter gradients before momentum and decay."""

    def norm(g):
        return torch.linalg.vector_norm(g)

    def cosine(g, h):
        return torch.dot(g, h) / (norm(g) * norm(h)).clamp_min(1e-12)

    def clipped(g):
        return g * (5 / (norm(g) + 1e-6)).clamp(max=1)

    arc, res = grads["A0"], grads["Residual"]
    ref = clipped(arc)
    effect = clipped(arc + beta * res) - ref
    out = {"arc_norm": norm(arc)}
    for key in ("Residual", "Cosine", "Degree", "Matched"):
        g = grads[key]
        delta = clipped(arc + beta * g) - ref
        out[key + "_norm_ratio"] = beta * norm(g) / norm(arc)
        out[key + "_arc_cos"] = cosine(g, arc)
        out[key + "_res_cos"] = cosine(g, res)
        out[key + "_clip_change"] = norm(delta) / norm(ref)
        out[key + "_clip_difference"] = norm(delta - effect) / norm(ref)
    return out


def batch_probe(model, x, labels, blocks, plans):
    groups = labels.view(-1, 8)
    require(
        (groups == groups[:, :1]).all() and len(groups.unique()) == len(groups),
        "Expected one contiguous group of eight views per identity",
    )
    raw, arc = model(x, labels)
    unit = F.normalize(raw, dim=1).reshape(len(groups), 8, -1)
    cos = (unit @ unit.transpose(1, 2)).clamp(-1, 1)
    weights = rules(cos)
    objectives = {"A0": arc}
    for key, w in weights.items():
        value = ((1 - cos) * w).sum()
        if key in ("Residual", "Cosine"):
            actual, _ = auxiliary(raw, labels, plans[key]["graph"])
            torch.testing.assert_close(actual, value, atol=2e-6, rtol=2e-5)
            value = actual
        objectives[key] = value
    params = [p for p in model.parameters() if p.requires_grad]
    grads = {}
    for i, (key, loss) in enumerate(objectives.items()):
        pieces = torch.autograd.grad(
            loss, params, allow_unused=True, retain_graph=i + 1 < len(objectives)
        )
        grads[key] = torch.cat(
            [
                (g if g is not None else torch.zeros_like(p)).flatten()
                for g, p in zip(pieces, params, strict=True)
            ]
        )
    stats = edge_summary(weights, blocks, cos)
    stats.update(gradient_summary(grads, plans["Residual"]["graph"]["beta"]))
    values = torch.stack(list(stats.values()))
    require(torch.isfinite(values).all(), "Invalid diagnostic")
    return dict(zip(stats, values.tolist(), strict=True))


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root", type=Path, default=Path("runs/face-residual-v1"))
    p.add_argument("--data", type=Path, default=Path("data/face-pilot-v1"))
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--device", choices=["cpu", "cuda"], default="cuda")
    p.add_argument("--output", type=Path, required=True)
    args = p.parse_args()
    if args.output.exists():
        raise FileExistsError(args.output)
    torch.set_num_threads(2)
    torch.backends.cudnn.deterministic = True
    rows = checkpoints(args.root, args.data, args.seed)
    prefix = args.root / "warmup" / f"seed-{args.seed}"
    rows.insert(0, ("warmup", prefix / "last.pt", read(prefix / "run.json")))
    plans = variants(config(args.data), args.seed)
    ds = _Folder(args.data / "train", 0, True, False, set(), set())
    require(ds.fingerprint == TRAINING["train"], "Unexpected pilot")
    ds.flip = False
    # Use separate draws with no augmentation, identical across counterfactuals.
    sampler = PKBatchSampler(ds.labels, 16, 8, 16, seed=509)
    batches = []
    for indices in sampler:
        x, y = zip(*(ds[i] for i in indices), strict=True)
        blocks = torch.tensor([int(ds.paths[i].stem) // 18 for i in indices]).view(-1, 8)
        batches.append((torch.stack(x), torch.tensor(y), blocks))
    results = []
    for name, path, run in rows:
        epoch = 2 if name == "warmup" else 30
        snap = checked_snapshot(path, run, epoch)
        net = build_model(run["config"]["model"], 1400)
        net.encoder.load_state_dict(snap["encoder"])
        net.head.load_state_dict(snap["head"])
        # Use batch normalization in training mode. Buffers stay in this disposable copy.
        net.train().to(args.device)
        for i, batch in enumerate(batches):
            stats = batch_probe(net, *(t.to(args.device) for t in batch), plans)
            results.append({"model": name, "seed": args.seed, "epoch": epoch, "batch": i, **stats})
        del net, snap
        print(f"Probed {name}", flush=True)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("x", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(results[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(results)


if __name__ == "__main__":
    main()
