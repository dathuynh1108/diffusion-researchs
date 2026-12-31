"""How well do eight views signal the difficulty of two different views of that ID?"""

import argparse
import csv
from itertools import combinations
from pathlib import Path

import torch
import torch.nn.functional as F

from ..artifacts import inference_model
from ..data import _Folder
from ..evaluate import extract
from .paired_test import _split
from .residual_probe import rules
from .score import SEEDS, TRAINING, checked_snapshot, panel, require
from .verification_errors import errors


def draws(n, seed=571):
    """Four appearances per omitted pair. Each 16-ID batch has distinct people."""
    if n < 16 or n % 4:
        raise ValueError("Need at least 16 identities and a multiple of four")
    rng = torch.Generator().manual_seed(seed)
    pairs = torch.tensor(list(combinations(range(10), 2)))
    keep = torch.tensor([[i for i in range(10) if i not in pair] for pair in pairs.tolist()])
    perm = torch.rand(n, 45, generator=rng).argsort(1)
    people, choices = [], []
    for i in range(45):
        ids = torch.randperm(n, generator=rng).repeat(4)
        people.append(ids)
        choices.append(perm[ids, (4 * i + torch.arange(4).repeat_interleave(n)) % 45])
    person = torch.cat(people)
    choice = torch.cat(choices)
    return person.view(-1, 16), keep[choice].view(-1, 16, 8), pairs[choice].view(-1, 16, 2)


def select(cos):
    """Input is [batch, person, view, view]. The held-out pair is never included."""
    eye = torch.eye(8, dtype=torch.bool)
    off = ~eye
    dense = rules(cos.flatten(0, 1))
    matrices = {"Uniform": off.expand_as(cos).to(cos)}
    for name in ("Cosine", "Residual", "Degree"):
        matrices[name] = dense[name].view_as(cos)
    for name in ("Pooled", "Centered"):
        s = cos
        if name == "Centered":
            s = cos - cos[:, :, off].mean(2)[:, :, None, None]
        affinity = (8 * s).exp()
        mean = affinity[:, :, off].mean((1, 2))
        delta = (1 - affinity / mean[:, None, None, None]) / 7
        matrices[name] = torch.where((delta > 1e-7) & off, delta, 0)
    result = {}
    for name, w in matrices.items():
        total = w.sum((1, 2, 3), keepdim=True)
        require((total > 0).all(), f"Undefined {name} selection on a tied batch")
        result[name] = w / total
    return result


@torch.no_grad()
def audit(z, blocks, cut):
    """Compare selected errors and the mass assigned to people with omitted errors."""
    x = F.normalize(z.double(), dim=-1)
    cos = (x @ x.transpose(1, 2)).clamp(-1, 1)
    ids, keep, held = draws(len(x))
    data = {}
    for subjects, subset, pair in zip(
        ids.split(128), keep.split(128), held.split(128), strict=True
    ):
        s = cos[subjects[:, :, None, None], subset[:, :, :, None], subset[:, :, None, :]]
        left, right = pair.unbind(-1)
        missed = cos[subjects, left, right] < cut
        across = blocks[subjects, left] != blocks[subjects, right]
        for name, w in select(s).items():
            mass = w.sum((2, 3))
            batch = torch.stack(
                [
                    (w * (s < cut)).sum((1, 2, 3)),
                    (mass * missed).sum(1),
                    (mass * missed * across).sum(1),
                    (mass * across).sum(1),
                    0.5 / w.square().sum((1, 2, 3)),
                    1 / mass.square().sum(1),
                ],
                dim=1,
            )
            data.setdefault(name, []).append(batch)
    for name, parts in data.items():
        seen, omitted, difficult, cross, ess, effective = torch.cat(parts).mean(0).tolist()
        yield {
            "selector": name,
            "seen_miss_mass": seen,
            "omitted_miss_mass": omitted,
            "omitted_across_miss_rate": difficult / cross,
            "omitted_within_miss_rate": (omitted - difficult) / (1 - cross),
            "effective_pairs": ess,
            "effective_ids": effective,
        }


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--data", type=Path, default=Path("data/face-pilot-v1"))
    p.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    p.add_argument("--output", type=Path, required=True)
    args = p.parse_args()
    if args.output.exists():
        raise FileExistsError(args.output)
    torch.set_num_threads(2)
    ds = _Folder(args.data / "val", 1400, False, False, set(), set(), cache_rgb=True)
    require(ds.fingerprint == TRAINING["val"], "Expected the original pilot development data")
    blocks = torch.tensor([int(p.stem) // 18 for p in ds.paths]).view(300, 10)
    records = []
    for epoch, root in [(30, "runs/face-full"), (77, "runs/face-long")]:
        for _, seed, _, path, run in panel(Path(root), ["A0"], SEEDS, epoch, short=epoch == 30):
            net = inference_model(checked_snapshot(path, run, epoch)).to(args.device)
            z, y = extract(net, ds, args.device, 128)
            require(y.tolist() == ds.labels, "Image order changed")
            ref = errors(z, _split(y), far=0.001)
            rows = list(audit(z.view(300, 10, -1), blocks, ref.threshold))
            require(abs(rows[0]["omitted_miss_mass"] - ref.misses.mean()) < 1e-10, "Order")
            records.extend({"epoch": epoch, "seed": seed, **r} for r in rows)
            print(f"Probed A0 epoch {epoch}, seed {seed}", flush=True)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("x", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(records[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(records)


if __name__ == "__main__":
    main()
