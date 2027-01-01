"""Post-plan, fixed 128D sensitivity checks. No refitting on CFP scores."""

import argparse
from pathlib import Path

import numpy as np

from .benchmark import write
from .cfp import load
from .compact_eval import contrasts, scores
from .compact_head import CompactHead
from .compact_teacher import moments, solve, whitening
from .single_data import training
from .single_stats import summarize


def measure(matrix, scale, panel, reps=0):
    head = CompactHead(solve(matrix, scale, 128), np.zeros(len(scale)))
    return summarize(scores(head.encode(panel)), reps=reps)


def repeats(groups, panel, encoder):
    """Change owners, preserve approximate shot mix. Seeds share the test panel."""
    for seed in range(800, 820):
        rng = np.random.default_rng(seed)
        subset = [v[rng.permutation(len(v))[: int(0.8 * len(v))]] for v in groups]
        fit = moments(subset)
        scale = whitening(fit.total, fit.strength(128))
        row = {"encoder": encoder, "seed": seed, "owners": sum(map(len, subset))}
        for name in ("two", "two_move", "uniform", "mix_move"):
            transform = scale if name in ("uniform", "mix_move") else np.eye(len(scale))
            row[name] = measure(fit.graphs[name], transform, panel)["log_tar"][0]
        yield dict(
            **row,
            effect=row["two_move"] - row["two"],
            topology=row["mix_move"] - row["uniform"],
        )


def factorial(groups, panel, encoder):
    """Change return treatment for 2-shot and 3–4-shot people independently."""
    low, high = moments(groups[:1]), moments(groups[1:])
    identity = np.eye(len(low.total))
    samples = {}
    for left in ("two", "two_move"):
        for right in ("two", "two_move"):
            name = f"{left}/{right}"
            samples[name] = measure(
                low.graphs[left] + high.graphs[right], identity, panel, 2000
            )
    for lhs, rhs in (
        (("two_move/two",), ("two/two",)),
        (("two/two_move",), ("two/two",)),
        (("two_move/two_move",), ("two/two",)),
        (("two_move/two_move", "two/two"), ("two_move/two", "two/two_move")),
    ):
        yield dict(
            encoder=encoder,
            lhs="+".join(lhs),
            rhs="+".join(rhs),
            **contrasts(samples, lhs, rhs),
        )


def exclusion(train, cfp):
    """Sensitivity only. Exclude whole LFW groups close to CFP in either view."""
    masks = []
    for index in (1, 2, 3):
        keep = np.ones(len(train["vit"][index]), dtype=bool)
        for encoder in ("cnn", "vit"):
            x = train[encoder][index]
            y = cfp[encoder].z.reshape(-1, 512)
            for start in range(0, len(x), 64):
                block = x[start : start + 64] @ y.T
                keep[start : start + len(block)] &= block.max(axis=(1, 2)) < 0.4
        masks.append(keep)
    return masks


def run(lfw, cfp, out):
    train, panel = training(lfw), load(cfp)
    masks = exclusion(train, panel)
    seeds, ablations, screened = [], [], []
    for encoder in ("vit", "cnn"):
        groups, z = train[encoder][1:], panel[encoder].z[316:]
        ablations.extend(factorial(groups, z, encoder))
        kept = [v[mask] for v, mask in zip(groups, masks, strict=True)]
        fit = moments(kept)
        samples = {
            name: measure(fit.graphs[name], np.eye(512), z, 2000)
            for name in ("two", "two_move")
        }
        screened.append(
            dict(
                encoder=encoder,
                owners=sum(map(len, kept)),
                images=sum(len(v) * v.shape[1] for v in kept),
                **contrasts(samples, ("two_move",), ("two",)),
            )
        )
        seeds.extend(repeats(groups, z, encoder))
    write(out / "resampling.csv", seeds)
    write(out / "factorial.csv", ablations)
    write(out / "exclusion.csv", screened)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for flag in ("lfw", "cfp", "out"):
        p.add_argument("--" + flag, type=Path, required=True)
    args = p.parse_args()
    run(args.lfw, args.cfp, args.out)
