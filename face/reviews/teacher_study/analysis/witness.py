"""Extra views as learning targets. Local geometry only, no parameter updates."""

import argparse
from pathlib import Path

import numpy as np
import torch
from face.losses import auxiliary

from .benchmark import write
from .cfp import load, unit
from .side import arrange


def project(x, axis):
    return x - (x * axis).sum() / axis.square().sum() * axis


def fit_directions(front, pair, shift):
    n, k = front.shape[0], 8
    z = front[:, :k].flatten(0, 1).detach().clone().requires_grad_()
    labels = torch.arange(n).repeat_interleave(k)
    mass = auxiliary(z, labels, {"mode": "mass", "steps": [1, 2, 3, 4]})[0]
    a3 = -torch.autograd.grad(mass, z)[0]
    anchors = z.detach()

    def pull(target):
        vec = target.repeat_interleave(k, 0)
        return vec - anchors * (vec * anchors).sum(1, keepdim=True)

    return (
        anchors,
        a3,
        {
            "A3": a3,
            "front1": pull(front[:, 8]),
            "front2": pull(front[:, 8:10].mean(1)),
            "profile2": pull(pair.mean(1)),
            "wrong_owner": pull(pair.mean(1).roll(1, 0)),
            "common": pull(shift.expand(n, -1)),
            "left": pull(pair[:, 0]),
            "right": pull(pair[:, 1]),
        },
    )


def evaluate(anchors, a3, dirs, probe, index):
    n = len(probe)
    labels = torch.arange(n).repeat_interleave(len(anchors) // n)
    best = (
        (anchors @ probe.T)
        .masked_fill(labels[:, None] == torch.arange(n), -torch.inf)
        .argmax(1)
    )
    res = {}
    for kind, d in dirs.items():
        label = kind
        if kind in ("left", "right"):
            label = "same" if index == int(kind == "right") else "opposite"
        for remove in [False, True]:
            if remove and kind == "A3":
                continue
            x = project(d, a3) if remove else d
            x = x / (x.square().sum(1).mean().sqrt())
            # At the current point these directions are tangent to the unit sphere.
            true = (x * probe[labels]).sum(1).mean()
            neg = (x * probe[best]).sum(1).mean()
            res[(label, remove)] = np.array(
                [float(true), float(neg), float(true - neg)]
            )
    return res


def run(panel):
    rows = []
    for model, data in panel.items():
        f, s, _ = arrange(data[100:])
        x = data.z[:100]
        shift = torch.tensor(unit(x[:, 10:].mean((0, 1)) - x[:, :10].mean((0, 1))))
        batches = []
        for i in range(0, 128, 16):
            f0, s0 = torch.tensor(f[i : i + 16]), torch.tensor(s[i : i + 16])
            turns = []
            for negative_slot in (0, 1):
                for r in (2, 3):
                    args = fit_directions(f0, s0[:, [negative_slot, r]], shift)
                    for idx, slot in enumerate((1 - negative_slot, 5 - r)):
                        turns.append(evaluate(*args, s0[:, slot], idx))
            batches.append(
                {key: np.mean([t[key] for t in turns], 0) for key in turns[0]}
            )
        for key in batches[0]:
            label, remove = key
            g, neg, slope = np.mean([b[key] for b in batches], 0)
            contrast = np.array([b[key][2] - b[("front2", remove)][2] for b in batches])
            rows.append(
                {
                    "encoder": model,
                    "target": label,
                    "projected": remove,
                    "blocks": len(batches),
                    "genuine": g,
                    "nearest": neg,
                    "margin": slope,
                    "delta_front2": contrast.mean(),
                    "better": sum(contrast > 0),
                    "min_delta": min(contrast),
                    "max_delta": max(contrast),
                }
            )
    return rows


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("cache", type=Path)
    p.add_argument("output", type=Path)
    args = p.parse_args()
    torch.set_num_threads(2)
    write(args.output / "witness.csv", run(load(args.cache)))
