"""Post-hoc local derivative experiment using the original face package, no training."""

import argparse
from pathlib import Path

import numpy as np
import torch
from face.graph import log_affinity, powers, teacher_transition, transition
from face.losses import auxiliary, row_kl
from torch.nn.functional import normalize

from .benchmark import write
from .cfp import load

STEPS = (1, 2, 3, 4)


def margin(z, q, n, k):
    labels = torch.arange(n).repeat_interleave(k)
    probes = torch.arange(n).repeat_interleave(len(q) // n)
    pos = labels[:, None] == probes
    scores = normalize(z) @ normalize(q).T
    return scores[pos].mean() - scores.masked_fill(pos, -torch.inf).amax(1).mean()


def conditional(student, teacher, same, steps=STEPS):
    target = powers(teacher, STEPS)
    terms = []
    for t in steps:
        s = student[t] * same
        terms.append(row_kl(s / s.sum(1, keepdim=True), target[t]).mean())
    return torch.stack(terms).mean()


def audit_batch(panel, model, slots, shuffle, extra=False):
    n, k = len(panel[model].z), len(slots)

    def vectors(name):
        return torch.tensor(panel[name].z[:, slots]).flatten(0, 1)

    z = vectors(model).requires_grad_()
    other = vectors("vit" if model == "cnn" else "cnn")
    q = torch.tensor(panel[model].z[:, 12:14]).flatten(0, 1)
    lab = torch.arange(n).repeat_interleave(k)
    same = lab[:, None] == lab
    mass = auxiliary(z, lab, {"mode": "mass", "steps": list(STEPS)})[0]
    full = auxiliary(
        z, lab, {"mode": "align", "steps": list(STEPS), "conditional_multiplier": 10}
    )[0]
    logk = log_affinity(z, 0.25)

    def target(x):
        return teacher_transition(log_affinity(x.detach(), 0.25), same)

    student = powers(transition(logk), STEPS)
    losses = {"A3": mass, "A5v2": full}
    for name, t in {
        "self": target(z),
        "cross": target(other),
        "cross_swap": target(other[shuffle]),
        "self_swap": target(z[shuffle]),
        "uniform": teacher_transition(logk, same, uniform=True),
    }.items():
        losses[name] = conditional(student, t, same)
        if extra and name in ("cross", "cross_swap", "uniform"):
            losses[name + "_full"] = mass + 10 * losses[name]
            losses[name + "_later"] = mass + 10 * conditional(
                student, t, same, STEPS[1:]
            )
    torch.testing.assert_close(losses["self"] * 10, full - mass, atol=2e-12, rtol=1e-9)
    losses["oracle"] = -margin(z, q, n, k)
    directions = {
        name: -torch.autograd.grad(loss, z, retain_graph=True)[0]
        for name, loss in losses.items()
    }
    torch.testing.assert_close(
        directions["self"] * 10,
        directions["A5v2"] - directions["A3"],
        atol=2e-12,
        rtol=1e-9,
    )

    def cosine(g, h):
        return float(torch.dot(g.flatten(), h.flatten()) / (g.norm() * h.norm()))

    if extra:
        positive = normalize(z) @ normalize(q).T
        own = lab[:, None] == torch.arange(n).repeat_interleave(2)
        correct = torch.autograd.grad(positive[own].mean(), z)[0]
    out = {}
    for name, d in directions.items():
        out[name] = {
            "loss": float(losses[name].detach()),
            "norm": float(d.norm()),
            "cos_mass": cosine(d, directions["A3"]),
            "cos_probe": cosine(d, directions["oracle"]),
            "slope": float(
                (d * directions["oracle"]).sum() / d.norm() * np.sqrt(len(d))
            ),
        }
        if extra:
            good = float((d * correct).sum() / d.norm() * np.sqrt(len(d)))
            out[name].update(genuine=good, nearest=good - out[name]["slope"])
    return out


def analyze(panel, extra=False):
    rows = []
    for kind, slots, sep in [
        ("frontal", list(range(8)), 8),
        ("mixed", list(range(6)) + [10, 11], 6),
    ]:
        for model in panel:
            rng = np.random.default_rng(4783)
            trials = []
            for i in range(29):
                idx = np.arange(128).reshape(16, 8)
                # Exchange columns only inside each person's view type.
                idx[:, :sep] = rng.permuted(idx[:, :sep], axis=1)
                if sep < 8:
                    idx[:, sep:] = rng.permuted(idx[:, sep:], axis=1)
                block = {k: data[i * 16 : (i + 1) * 16] for k, data in panel.items()}
                trials.append(audit_batch(block, model, slots, idx.ravel(), extra))
            for name in trials[0]:
                item = {
                    k: np.mean([t[name][k] for t in trials]) for k in trials[0][name]
                }
                rows.append(
                    dict(
                        encoder=model,
                        views=kind,
                        objective=name,
                        batches=len(trials),
                        **item,
                        positive=sum(t[name]["slope"] > 0 for t in trials),
                        beats_mass=sum(
                            t[name]["slope"] > t["A3"]["slope"] for t in trials
                        ),
                        beats_swap=sum(
                            t[name]["slope"] > t[name + "_swap"]["slope"]
                            for t in trials
                        )
                        if name in ("self", "cross")
                        else None,
                    )
                )
    return rows


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("cache", type=Path)
    p.add_argument("output", type=Path)
    p.add_argument("--extra", action="store_true")
    args = p.parse_args()
    torch.set_num_threads(2)
    name = "teacher_extra.csv" if args.extra else "teacher.csv"
    write(args.output / name, analyze(load(args.cache), args.extra))
