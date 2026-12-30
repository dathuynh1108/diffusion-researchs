"""Audit frozen DigiFace encoders on matched training and development panels.

Only scalar diagnostics leave this process. The test split is never opened.
"""

import argparse
import csv
import math
import random
from collections import defaultdict
from pathlib import Path
from statistics import mean

import torch
import torch.nn.functional as F
from torch.utils.data import Subset

from .artifacts import inference_model, load_snapshot
from .data import build_data
from .graph import first_exit, log_affinity, powers, teacher_transition, transition
from .losses import row_kl
from .probe import _effective_rank


def panel_indices(labels, identities, views, seed):
    """Keep training and development panel sizes and class multiplicities equal."""
    rng = random.Random(seed)
    groups = defaultdict(list)
    for i, y in enumerate(labels):
        groups[y].append(i)
    eligible = [g for g in groups.values() if len(g) >= views]
    if len(eligible) < identities:
        raise ValueError("Insufficient identities with the requested number of views")
    return [i for group in rng.sample(eligible, identities) for i in rng.sample(group, views)]


def centered_alignment(x, y):
    """Linear CKA of paired rows. Insensitive to an orthogonal change of basis."""
    x = x - x.mean(0)
    y = y - y.mean(0)
    denom = (x.T @ x).norm() * (y.T @ y).norm()
    return float((x.T @ y).square().sum() / denom) if denom > 0 else None


def _quantile(x, q):
    return float(x.kthvalue(max(1, math.ceil(x.numel() * q))).values)


@torch.no_grad()
def vector_stats(z, labels, reference):
    """Single gallery with self matches excluded. Ties do not count as wins."""
    if z.ndim != 2 or labels.shape != (len(z),) or reference.shape != z.shape:
        raise ValueError("Expected paired features and labels")
    if len(z) > 5000:
        raise ValueError("Use at most 5,000 images for this dense audit")
    for x in (z, reference):
        if not x.isfinite().all() or (x.norm(dim=1) == 0).any():
            raise ValueError("Expected finite nonzero vectors")
    raw_norm = z.double().norm(dim=1)
    z = F.normalize(z.double())
    reference = F.normalize(reference.double())
    sim = (z @ z.T).clamp(-1, 1)
    same = labels[:, None] == labels[None, :]
    positive = same.clone().fill_diagonal_(False)
    if not positive.any(1).all() or same.all():
        raise ValueError("Need two identities and a positive for every anchor")
    pos = sim[positive.triu(1)]
    neg = sim[(~same).triu(1)]
    closest = sim.masked_fill(same, -torch.inf).max(1).values
    best = sim.masked_fill(~positive, -torch.inf).max(1).values
    return {
        "norm_mean": float(raw_norm.mean()),
        "norm_sd": float(raw_norm.std()),
        "mean_direction": float(z.mean(0).norm()),
        "effective_rank": _effective_rank(z),
        "cka_to_a0": centered_alignment(z, reference),
        "genuine_p05": _quantile(pos, 0.05),
        "genuine_p50": _quantile(pos, 0.5),
        "impostor_p999": _quantile(neg, 0.999),
        "nearest_impostor_mean": float(closest.mean()),
        "nearest_margin_p05": _quantile(best - closest, 0.05),
        "top1": float((best > closest).double().mean()),
        "positives_beating_closest_impostor": float(
            (sim > closest[:, None])[positive].double().mean()
        ),
    }


@torch.no_grad()
def graph_stats(z, labels, epsilon):
    """One P×K graph. The hard teacher and student use the same features."""
    z = z.double()
    same = labels[:, None] == labels[None, :]
    if not (same.sum(1) >= 2).all() or same.all():
        raise ValueError("A graph needs positive and negative neighbors for every anchor")
    k = log_affinity(z, epsilon)
    student = transition(k)
    teacher = teacher_transition(k, same)
    retention = student.masked_fill(~same, 0).sum(1)
    class_avg = (same.double() @ retention) / same.sum(1)
    s = powers(student, [4])[4]
    t = powers(teacher, [4])[4]
    within = s.masked_fill(~same, 0)
    mass = within.sum(1)
    conditional = within / mass[:, None].clamp_min(1e-30)
    leak = s.masked_fill(same, 0).sum(1)
    exit4 = first_exit(student, same, [4])[4]
    return {
        "stay1_mean": float(retention.mean()),
        "stay1_within_id_rms": float((retention - class_avg).square().mean().sqrt()),
        "leak4": float(leak.mean()),
        "return4": float((exit4 - leak).mean()),
        "self4": float(s.diagonal().mean()),
        "other_positive4": float(mass.mean() - s.diagonal().mean()),
        "mass_nll4": float(-mass.clamp_min(1e-30).log().mean()),
        "conditional_kl4": float(row_kl(conditional, t).mean()),
        "conditional_tv4": float(0.5 * (conditional - t).abs().sum(1).mean()),
        "teacher4_effective_neighbors": float(torch.special.entr(t).sum(1).exp().mean()),
    }


def graph_panel(z, labels, p=16, k=8, views=10, epsilons=(0.125, 0.25, 0.5)):
    """Disjoint groups drawn from the already shuffled panel, with no repeats."""
    width = p * views
    if len(z) < width or not 2 <= k <= views or p < 2:
        raise ValueError("Invalid panel shape")
    indices = (
        torch.arange(len(z) // width * width).reshape(-1, p, views)[:, :, :k].reshape(-1, p * k)
    )
    out = {}
    for eps in epsilons:
        records = [graph_stats(z[ix], labels[ix], eps) for ix in indices]
        for key in records[0]:
            out[f"{key}_eps{eps}"] = mean(d[key] for d in records)
    return out


def audit(args):
    from .evaluate import extract

    first = load_snapshot(args.root / "A0" / "seed-42" / "last.pt")
    settings = dict(first["config"]["data"], root=str(args.data), cache_rgb=True)
    data = build_data(settings, settings["seed"])
    # Fingerprints include the training flip policy. Compare unaugmented inputs.
    data["train"].flip = False
    panels = {name: Subset(ds, panel_indices(ds.labels, 300, 10, 412)) for name, ds in data.items()}
    fingerprints = {name: ds.fingerprint for name, ds in data.items()}
    del first
    for seed in (42, 43, 44):
        for root, epoch, methods in [
            (args.root, 77, ("A0", "A3", "A5v2", "A6", "A7", "warmup")),
            (args.short_root, 30, ("A0", "A3", "A6", "A7")),
        ]:
            if root is None:
                continue
            refs = {}
            for m in methods:
                path = root / m / f"seed-{seed}" / "last.pt"
                state = load_snapshot(path)
                cfg = state["config"]
                warm = m == "warmup"
                if (
                    cfg["seed"] != seed
                    or cfg["experiment"] != ("A0" if warm else m)
                    or state["epoch"] != (2 if warm else epoch)
                    or cfg["train"]["epochs"] != epoch
                    or state["fingerprints"] != fingerprints
                ):
                    raise ValueError(f"Unexpected checkpoint or fingerprint at {path}")
                model = inference_model(state).encoder.to(args.device)
                for split, ds in panels.items():
                    z, y = extract(model, ds, args.device, 128)
                    if m == "A0":
                        refs[split] = z
                    row = {
                        "method": m,
                        "seed": seed,
                        "epoch": state["epoch"],
                        "split": split,
                    }
                    yield {
                        **row,
                        **vector_stats(z, y, refs[split]),
                        **graph_panel(z, y),
                    }
                del model, state
                print(f"Audited {m} / {seed} / schedule {epoch}", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path("runs/face-long/results"))
    parser.add_argument("--short-root", type=Path)
    parser.add_argument("--data", type=Path, default=Path("data/face-pilot-v1"))
    parser.add_argument(
        "--device",
        choices=["cuda", "cpu"],
        default="cuda" if torch.cuda.is_available() else "cpu",
    )
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    args.output.parent.mkdir(exist_ok=True, parents=True)
    with args.output.open("x", encoding="utf-8", newline="") as f:
        for i, row in enumerate(audit(args)):
            if i == 0:
                writer = csv.DictWriter(f, fieldnames=list(row))
                writer.writeheader()
            writer.writerow(row)
            f.flush()


if __name__ == "__main__":
    main()
