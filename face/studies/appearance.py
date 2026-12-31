"""Within-identity structure on development images, indexed by filename blocks."""

import argparse
import csv
from itertools import combinations
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from ..artifacts import inference_model
from ..data import _Folder
from ..evaluate import extract
from .paired_test import METHODS
from .score import SEEDS, TRAINING, checked_snapshot, panel


def teacher_views(cos, match):
    """Compute the fixed teacher targets on all K=8 subsets of ten views."""
    subsets = torch.tensor(list(combinations(range(10), 8)))
    a, b = subsets[:, :, None], subsets[:, None, :]
    eye = torch.eye(8, dtype=torch.bool)
    within = match[:, a, b]
    logits = (cos[:, a, b] * 8).masked_fill(eye, -torch.inf)
    t = logits.softmax(-1)
    degree = logits.exp().sum(-1)
    stationary = F.normalize(degree.unsqueeze(-2).expand_as(t).masked_fill(eye, 0), p=1, dim=-1)
    walk = t
    direct = torch.zeros_like(t)
    for _ in range(3):
        walk = walk @ t
        direct += F.normalize(walk.masked_fill(eye, 0), p=1, dim=-1) / 3
    return within, (~eye).double() / 7, t, stationary, direct


def teacher_mass(cos, match):
    """Expected same-block weight across all K=8 subsets of each 10-view identity."""
    within, uniform, t, stationary, direct = teacher_views(cos, match)

    def mass(matrix):
        return (matrix * within).sum(-1).mean((1, 2))

    return {
        "uniform": mass(uniform),
        "one_hop": mass(t),
        "degree": mass(stationary),
        "a7": mass(direct),
    }


def measure(z, blocks):
    """All outputs are one scalar per identity. No threshold or gallery is used."""
    z = F.normalize(z.double(), dim=-1)
    n, views, _ = z.shape
    if views != 10 or blocks.shape != (n, 10):
        raise ValueError("Expected 10 views per identity")
    membership = F.one_hot(blocks, num_classes=4).double()
    size = membership.sum(1)
    if not (size.sort(1).values == torch.tensor([2, 2, 3, 3])).all():
        raise ValueError("Unexpected block sizes")
    eye = torch.eye(views, dtype=torch.bool)
    match = blocks[:, :, None] == blocks[:, None, :]
    cos = z @ z.transpose(1, 2)
    near = cos.masked_fill(eye, -torch.inf).argmax(2)
    residual = z - z.mean(1, keepdim=True)
    total = residual.square().sum((1, 2))
    if (total <= 1e-12).any():
        raise ValueError("Degenerate identity")
    sums = membership.transpose(1, 2) @ residual
    eta = (sums.square().sum(2) / size).sum(1) / total

    def score(mask):
        return ((cos * mask).sum(2) / mask.sum(2)).mean(1)

    same = score(match & ~eye)
    other = score(~match)
    out = {
        "within_cosine": same,
        "across_cosine": other,
        "gap": same - other,
        "same_nearest": match.gather(2, near[:, :, None]).double().mean((1, 2)),
        "eta_squared": eta,
        "adjusted": (3 * eta - 1) / 2,
    }
    out.update(teacher_mass(cos, match & ~eye))
    out["a7_excess"] = out["a7"] - out["uniform"]
    return {k: v.numpy() for k, v in out.items()}


def summarize(results, methods, seeds, n):
    draws = np.random.default_rng(101).integers(n, size=(5000, n))
    for m in methods:
        for key in results[m, seeds[0]]:

            def series(name, metric=key):
                return np.stack([results[name, s][metric] for s in seeds])

            a = series(m)
            center = a.mean(0)
            diff = center - series("A0").mean(0)

            def interval(values):
                return np.quantile(values[draws].mean(1), [0.025, 0.975])

            low, high = interval(center)
            lo, hi = interval(diff)
            yield {
                "method": m,
                "metric": key,
                "mean": center.mean(),
                "low": low,
                "high": high,
                "delta_a0": diff.mean(),
                "delta_low": lo,
                "delta_high": hi,
                **{f"seed_{s}": a[i].mean() for i, s in enumerate(seeds)},
            }


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--data", type=Path, default=Path("data/face-pilot-v1"))
    p.add_argument("--root", type=Path, default=Path("runs/face-long/results"))
    p.add_argument("--device", choices=("cuda", "cpu"), default="cuda")
    p.add_argument("--output", type=Path, required=True)
    args = p.parse_args()
    torch.set_num_threads(2)
    ds = _Folder(args.data / "val", 1400, False, False, set(), set(), cache_rgb=True)
    if (
        ds.fingerprint != TRAINING["val"]
        or ds.labels != torch.arange(1400, 1700).repeat_interleave(10).tolist()
    ):
        raise ValueError("Unexpected development panel")
    groups = torch.tensor([int(path.stem) // 18 for path in ds.paths]).reshape(300, 10)
    results = {}
    for m, s, e, path, run in panel(args.root, METHODS, SEEDS, 77):
        net = inference_model(checked_snapshot(path, run, e)).to(args.device)
        z, y = extract(net, ds, args.device, 128)
        if y.tolist() != ds.labels:
            raise ValueError("Image order changed")
        del net
        results[m, s] = measure(z.reshape(300, 10, -1), groups)
        print(m, s, "measured", flush=True)
    rows = list(summarize(results, METHODS, SEEDS, 300))
    args.output.parent.mkdir(exist_ok=True, parents=True)
    with args.output.open("x", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


if __name__ == "__main__":
    main()
