"""Locked LFW-to-CFP single-image study. Release aggregates only."""

import argparse
from pathlib import Path

import numpy as np

from .benchmark import write
from .cfp import load
from .compact_baselines import cross_encoder
from .compact_eval import contrasts, evaluate, scores
from .compact_head import CompactHead
from .compact_teacher import flatten, moments, projections, references
from .single_data import training

CANDIDATE = "mix_move_rank"
WIDTHS = (128, 64, 256)


def models(groups, paired, fit, k):
    for name, w, offset in references(groups, k):
        yield name, CompactHead(w, offset), ""
    for name, (w, offset) in paired.items():
        yield name, CompactHead(w[:, :k], offset), ""
    for name, w, strength in projections(fit, k):
        yield name, CompactHead(w, np.zeros(len(w))), strength


def comparisons(samples):
    for name in samples:
        if name not in (CANDIDATE, "mix_rank"):
            yield (CANDIDATE,), (name,)
    for label in ("plain", "rank"):
        for graph in ("two", "mix"):
            yield (f"{graph}_move_{label}",), (f"{graph}_{label}",)
            yield (f"{graph}_cut_{label}",), (f"{graph}_{label}",)
        yield (f"uniform_{label}",), (f"half_self_{label}",)
    for graph in ("two", "mix"):
        yield (
            (f"{graph}_move_plain", f"{graph}_rank"),
            (f"{graph}_plain", f"{graph}_move_rank"),
        )


def verify(panel, groups, paired, fit, prefix, heads):
    k = prefix["k"]
    rows = []
    samples = {}
    for name, head, strength in models(groups, paired, fit, k):
        if name == CANDIDATE:
            path = heads / f"{prefix['encoder']}_{k}.npz"
            head.save(path)
            head = CompactHead.load(path)
        cal, dev, test = (scores(head.encode(x)) for x in np.split(panel, 3))
        for split, s, reps in (("development", dev, 0), ("check", test, 2000)):
            metrics, draws = evaluate(cal, s, reps=reps)
            rows.append(
                dict(
                    **prefix,
                    split=split,
                    method=name,
                    alpha=strength,
                    width=head.matrix.shape[1],
                    **metrics,
                )
            )
            if reps:
                samples[name] = draws
    deltas = [
        dict(
            **prefix,
            lhs="+".join(lhs),
            rhs="+".join(rhs),
            **contrasts(samples, lhs, rhs),
        )
        for lhs, rhs in comparisons(samples)
    ]
    return rows, deltas


def run(lfw, cfp, out, heads):
    train = training(lfw)
    panel = load(cfp)
    rows, deltas, walk = [], [], []
    heads.mkdir(parents=True, exist_ok=False)
    for encoder, other in (("vit", "cnn"), ("cnn", "vit")):
        groups = train[encoder][1:]
        paired = cross_encoder(flatten(groups), flatten(train[other][1:]))
        fit = moments(groups)
        walk.extend(dict(encoder=encoder, rank=fit.rank, **r) for r in fit.returns)
        for k in WIDTHS:
            prefix = {"encoder": encoder, "k": k}
            records, diffs = verify(
                panel[encoder].z, groups, paired, fit, prefix, heads
            )
            rows.extend(records)
            deltas.extend(diffs)
            key = next(
                r
                for r in diffs
                if r["lhs"] == "two_move_plain" and r["rhs"] == "two_plain"
            )
            print(
                encoder,
                k,
                "two-step effect",
                key["log_tar_delta"],
                key["log_tar_low"],
                key["log_tar_high"],
                flush=True,
            )
    write(out / "walk.csv", walk)
    write(out / "scores.csv", rows)
    write(out / "contrasts.csv", deltas)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for flag in ("lfw", "cfp", "out", "heads"):
        p.add_argument("--" + flag, type=Path, required=True)
    args = p.parse_args()
    run(args.lfw, args.cfp, args.out, args.heads)
