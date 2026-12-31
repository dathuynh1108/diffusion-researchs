"""Counterfactual training-graph probes. Frozen encoders, no optimizer or test data."""

import argparse
import csv
import math
from itertools import chain
from pathlib import Path
from statistics import mean

import torch
import torch.nn.functional as F
from torch.utils.data import Subset

from ..artifacts import load_snapshot
from ..data import _Folder
from ..evaluate import extract
from ..graph import log_affinity, powers, teacher_transition, transition
from ..long_study import SEEDS
from ..losses import row_kl
from ..models import build_model
from .score import TRAINING


def training_panels(root, data, device):
    """Keep the query pool and disjoint reference gallery fixed for every network."""
    ds = _Folder(data / "train", 0, True, False, set(), set(), cache_rgb=True)
    ds.flip = False
    if (
        ds.fingerprint != TRAINING["train"]
        or ds.labels != torch.arange(1400).repeat_interleave(32).tolist()
    ):
        raise ValueError("Expected the balanced DigiFace training split")
    rng = torch.Generator().manual_seed(589)
    selected = torch.rand(1400, 32, generator=rng).argsort(1)[:, :16]
    indices = selected + torch.arange(1400)[:, None] * 32
    panel = Subset(ds, indices.flatten().tolist())
    for method in ("A0", "warmup", "A5v2", "A7"):
        for seed in SEEDS:
            state = load_snapshot(root / method / f"seed-{seed}" / "last.pt")
            cfg = state["config"]
            warm = method == "warmup"
            if (
                state["fingerprints"]["train"] != ds.fingerprint
                or cfg["seed"] != seed
                or cfg["experiment"] != ("A0" if warm else method)
                or state["epoch"] != (2 if warm else 77)
                or cfg["train"]["epochs"] != 77
                or (cfg["train"]["p"], cfg["train"]["k"]) != (16, 8)
            ):
                raise ValueError("Unexpected data or checkpoint")
            net = build_model(cfg["model"], 1400)
            net.encoder.load_state_dict(state["encoder"])
            net.head.load_state_dict(state["head"])
            del state
            net.eval().requires_grad_(False).to(device)
            features, _ = extract(net.encoder, panel, device, 128)
            weights = net.head.weight.detach().cpu()
            del net
            print(f"Extracted {method} seed {seed}", flush=True)
            yield method, seed, features.reshape(1400, 16, -1), weights


def walk_terms(z, labels, peer=None):
    """Exact pilot objectives up to detached constants, plus path counterfactuals."""
    same = labels[:, None] == labels[None, :]
    off = same.clone().fill_diagonal_(False)
    if not (off.sum(1) >= 2).all() or same.all():
        raise ValueError("Each row needs at least two positives and one negative")
    kernel = log_affinity(z, 0.25)
    p = transition(kernel)
    q = p.masked_fill(~same, 0)
    depths = (1, 2, 3, 4)
    student = powers(p, depths)
    teacher = powers(teacher_transition(kernel, same), depths)
    killed = powers(q, depths)
    mass, residual, clean, survival = [], [], [], []
    direct = torch.zeros_like(p)
    for t in depths:
        inside = student[t].masked_fill(~same, 0)
        mass.append(-inside.sum(1).log())
        survival.append(-killed[t].sum(1).log())
        residual.append(row_kl(F.normalize(inside, p=1), teacher[t]))
        clean.append(row_kl(F.normalize(killed[t], p=1), teacher[t]))
        if t > 1:
            direct += F.normalize(teacher[t].masked_fill(~off, 0), p=1) / 3
    uniform = F.normalize(off.double(), p=1)
    # Reassign views within each identity on both axes. This preserves
    # the spectrum, mean row entropy, diagonal policy and positive support.
    order = torch.arange(len(z))
    for group in labels.unique():
        positions = order[labels == group]
        order[labels == group] = positions.roll(1)
    shuffled = direct[order][:, order]
    base = torch.stack(mass).mean()
    extra = 10 * torch.stack(residual).mean()
    losses = {
        "a1": row_kl(p, uniform).mean(),
        "a2": mass[0].mean(),
        "a3": base,
        "survival_mass": torch.stack(survival).mean(),
        "extra": extra,
        "survival_extra": 10 * torch.stack(clean).mean(),
        "a7": row_kl(p, direct).mean(),
        "reassigned": row_kl(p, shuffled).mean(),
    }
    if peer is not None:
        # Use the next seed's final A0 only as a diagnostic teacher. Keep t=1
        # mass-only as it is in A5v2, including with the independent teacher.
        other = powers(teacher_transition(log_affinity(peer, 0.25), same), depths)
        flat = powers(uniform, depths)
        real, control, uniform_walk = [], [], []
        for t in (2, 3, 4):
            predicted = F.normalize(student[t].masked_fill(~same, 0), p=1)
            real.append(row_kl(predicted, other[t]))
            control.append(row_kl(predicted, other[t][order][:, order]))
            uniform_walk.append(row_kl(predicted, flat[t]))
        losses["peer"] = (10 / 4) * sum(real).mean()
        losses["peer_reassigned"] = (10 / 4) * sum(control).mean()
        losses["peer_uniform"] = (10 / 4) * sum(uniform_walk).mean()
    with torch.no_grad():
        # A row-wise Bernoulli KL isolates just the distinction between
        # returning to the query and reaching a *different* positive.
        def binary(x):
            d = F.normalize(x, p=1).diagonal()
            return torch.stack([d, 1 - d], 1)

        stats = {
            "stay1": q.sum(1),
            "end4": inside.sum(1),
            "survive4": killed[4].sum(1),
            "kl4": residual[3].detach(),
            "survival_kl4": clean[3].detach(),
            "self_kl4": row_kl(binary(inside), binary(teacher[4])),
            "a7_tv": (direct - uniform).abs().sum(1) / 2,
            "a7_hardest_weight": direct.gather(
                1, kernel.masked_fill(~off, torch.inf).argmin(1, keepdim=True)
            ).flatten(),
        }
    return losses, stats


def gallery_targets(features, anchors, k=8):
    """Find the least similar genuine and most similar impostor on disjoint views."""
    n, views, _ = features.shape
    if views != 2 * k or n < 2:
        raise ValueError("Expected two equal panels for at least two identities")
    query = F.normalize(features[anchors, :k].double(), dim=-1)
    gallery = F.normalize(features[:, k:].double(), dim=-1).flatten(0, 1)
    scores = query @ gallery.T
    same = anchors[:, None, None] == torch.arange(n).repeat_interleave(k)
    pos = scores.masked_fill(~same, torch.inf).argmin(-1)
    neg = scores.masked_fill(same, -torch.inf).argmax(-1)
    return gallery[pos], gallery[neg], neg // k


def neighborhoods(weights, anchors, rng, p=16):
    """Select classes without using the gallery or a query embedding."""
    n = len(weights)
    if not 2 <= p <= n:
        raise ValueError("Invalid neighborhood size")
    w = F.normalize(weights.double())
    random_scores = torch.rand(len(anchors), n, generator=rng)
    for name, scores in (("random", random_scores), ("nearest", w[anchors] @ w.T)):
        scores[torch.arange(len(anchors)), anchors] = torch.inf
        yield name, scores.topk(p, 1).indices


def probe(raw, ids, ref_pos, ref_neg, closest, peer=None):
    """Measure whole-loss derivatives on the first (matched) identity only."""
    k = len(ref_pos)
    z = raw[ids, :k].flatten(0, 1).double().requires_grad_()
    labels = ids.repeat_interleave(k)
    other = None if peer is None else peer[ids, :k].flatten(0, 1).double()
    losses, stats = walk_terms(z, labels, other)
    current = F.normalize(z[:k])
    # A negative dot product between descent directions and the local loss
    # gradient improves this margin. We report cosines between gradients.
    positive = -(current * ref_pos).sum(1).mean()
    negative = (current * ref_neg).sum(1).mean()

    def grad(loss):
        return torch.autograd.grad(loss, z, retain_graph=True)[0][:k].flatten()

    def cos(x, y):
        return float(F.cosine_similarity(x, y, dim=0, eps=1e-20))

    gp, gn = grad(positive), grad(negative)
    g = {name: grad(value) for name, value in losses.items()}
    g["a5v2"] = g["a3"] + g["extra"]
    g["a7_delta"] = g["a7"] - g["a1"]
    sims = current.detach() @ F.normalize(z[k:].detach()).T
    result = {key: float(value[:k].mean()) for key, value in stats.items()}
    result.update(
        {
            "nearest_id_hit": float(torch.isin(closest, ids[1:]).double().mean()),
            "max_negative": float(sims.max(1).values.mean()),
            "extra_over_a3": float(g["extra"].norm() / g["a3"].norm()),
            "survival_extra_over_a3": float(g["survival_extra"].norm() / g["a3"].norm()),
            "survival_cos_extra": cos(g["survival_extra"], g["extra"]),
            "a5v2_cos_a3": cos(g["a5v2"], g["a3"]),
            "a3_cos_a2": cos(g["a3"], g["a2"]),
            "a3_over_a2": float(g["a3"].norm() / g["a2"].norm()),
            "a7_cos_a1": cos(g["a7"], g["a1"]),
            "a7_over_a1": float(g["a7"].norm() / g["a1"].norm()),
        }
    )
    for name, direction in g.items():
        result[name + "_margin"] = cos(direction, gp + gn)
        result[name + "_positive"] = cos(direction, gp)
        result[name + "_negative"] = cos(direction, gn)
        if name.startswith("peer"):
            result[name + "_over_a3"] = float(direction.norm() / g["a3"].norm())
            result[name + "_plus_a3_margin"] = cos(direction + g["a3"], gp + gn)
    if not all(math.isfinite(v) for v in result.values()):
        raise ValueError("Invalid probe metrics")
    return result


def inspect_panel(method, seed, features, weights, count, peer=None):
    rng = torch.Generator().manual_seed(1217)
    anchors = torch.randperm(len(weights), generator=rng)[:count]
    targets = gallery_targets(features, anchors)
    for sampler, groups in neighborhoods(weights, anchors, rng):
        rows = [
            probe(features, ids, pos, neg, closest, peer)
            for ids, pos, neg, closest in zip(groups, *targets, strict=True)
        ]
        yield {
            "method": method,
            "seed": seed,
            "sampler": sampler,
            "focal_ids": len(rows),
            **{key: mean(r[key] for r in rows) for key in rows[0]},
        }


def save(panels, count, output):
    if not 1 <= count <= 1400:
        raise ValueError("Use between 1 and 1400 focal IDs")
    rows, peers = [], {}
    panels = iter(panels)
    references = [next(panels) for _ in SEEDS]
    for method, seed, features, _ in references:
        if method != "A0" or seed not in SEEDS or seed in peers:
            raise ValueError("Expected one reference A0 per seed first")
        peers[seed] = features
    for panel in chain(references, panels):
        other_seed = SEEDS[(SEEDS.index(panel[1]) + 1) % len(SEEDS)]
        rows.extend(inspect_panel(*panel, count, peers[other_seed]))
        print(f"Measured {panel[0]} seed {panel[1]}", flush=True)
    output.parent.mkdir(exist_ok=True, parents=True)
    with output.open("x", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path("runs/face-long/results"))
    parser.add_argument("--data", type=Path, default=Path("data/face-pilot-v1"))
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cuda")
    parser.add_argument("--count", type=int, default=128)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.output.exists():
        raise FileExistsError(args.output)
    torch.set_num_threads(2)
    torch.backends.cudnn.deterministic = True
    save(training_panels(args.root, args.data, args.device), args.count, args.output)


if __name__ == "__main__":
    main()
