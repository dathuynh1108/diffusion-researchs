"""Compare epoch-77 errors at a fixed FAR on the original pilot validation set.

Each encoder calibrates its own threshold. Pair indices and embeddings stay in
memory. The four groups are filename index blocks, with no inferred attributes.
"""

import argparse
import csv
from dataclasses import dataclass
from itertools import combinations
from pathlib import Path

import numpy as np
import torch

from ..artifacts import inference_model
from ..data import _Folder
from ..evaluate import extract
from ..geometry import centered_alignment
from .paired_test import METHODS, _scores, _split, contrasts
from .score import LONG_EPOCHS, SEEDS, TRAINING, checked_snapshot, panel, require


@dataclass
class Errors:
    threshold: float
    misses: np.ndarray
    false_accepts: set[int]


def errors(z, split, far=0.001):
    """Match face.metrics by rejecting the full boundary tie."""
    require(0 < far < 1, "Expected FAR in (0, 1)")
    impostor, genuine = _scores(z, split)  # Negated cosine, excluded entries at +inf.
    budget = int(far * np.count_nonzero(~split["mask"]))
    cut = np.partition(impostor.ravel(), budget)[budget]
    return Errors(
        float(np.nextafter(-cut, np.inf)),
        genuine >= cut,
        set(np.flatnonzero(impostor < cut).tolist()),
    )


def changes(current, reference, within):
    misses, base = current.misses, reference.misses
    fa, ref_fa = current.false_accepts, reference.false_accepts
    fixes = base & ~misses
    regressions = ~base & misses
    return {
        "threshold": current.threshold,
        "reference_threshold": reference.threshold,
        "genuine": len(misses),
        "misses": misses.sum(),
        "reference_misses": base.sum(),
        "fixed": fixes.sum(),
        "regressed": regressions.sum(),
        "shared_misses": (base & misses).sum(),
        "within_block_genuine": within.sum(),
        "within_block_misses": (misses & within).sum(),
        "reference_within_block_misses": (base & within).sum(),
        "within_block_fixed": (fixes & within).sum(),
        "within_block_regressed": (regressions & within).sum(),
        "false_accepts": len(fa),
        "reference_false_accepts": len(ref_fa),
        "shared_false_accepts": len(fa & ref_fa),
        "fixed_false_accepts": len(ref_fa - fa),
        "new_false_accepts": len(fa - ref_fa),
    }


def consistent(current, reference, within):
    """Count the very same pair changing in the same direction under every seed."""
    misses = np.stack([x.misses for x in current])
    base = np.stack([x.misses for x in reference])
    fixes = (base & ~misses).all(axis=0)
    regressions = (~base & misses).all(axis=0)
    return {
        "missed_every_seed": misses.all(axis=0).sum(),
        "reference_missed_every_seed": base.all(axis=0).sum(),
        "fixed_every_seed": fixes.sum(),
        "regressed_every_seed": regressions.sum(),
        "within_block_fixed_every_seed": (fixes & within).sum(),
        "within_block_regressed_every_seed": (regressions & within).sum(),
        "false_accept_every_seed": len(set.intersection(*(x.false_accepts for x in current))),
        "reference_false_accept_every_seed": len(
            set.intersection(*(x.false_accepts for x in reference))
        ),
    }


def run(args):
    ds = _Folder(args.data / "val", 1400, False, False, set(), set(), cache_rgb=True)
    require(ds.fingerprint == TRAINING["val"], "Unexpected pilot validation fingerprint")
    split = _split(ds.labels)
    i, j = split["genuine"]
    blocks = np.array([int(p.stem) // 18 for p in ds.paths])
    within = blocks[i] == blocks[j]
    vectors, outcomes = {}, {}
    for method, seed, epoch, path, run_info in panel(args.root, METHODS, SEEDS, LONG_EPOCHS):
        model = inference_model(checked_snapshot(path, run_info, epoch)).to(args.device)
        z, y = extract(model, ds, args.device, 128)
        require(y.tolist() == ds.labels, "Validation image order changed")
        vectors[method, seed] = z.double()
        outcomes[method, seed] = errors(z, split)
        del model
        print(f"Scored {method} seed={seed}", flush=True)

    paired, stable = [], []

    def compare(m, seed, ref, ref_seed):
        a, b = (m, seed), (ref, ref_seed)
        paired.append(
            {
                "method": m,
                "seed": seed,
                "reference": ref,
                "reference_seed": ref_seed,
                "cka": centered_alignment(vectors[a], vectors[b]),
                **changes(outcomes[a], outcomes[b], within),
            }
        )

    for m, ref in contrasts(METHODS):
        for seed in SEEDS:
            compare(m, seed, ref, seed)
        stable.append(
            {
                "method": m,
                "reference": ref,
                **consistent(
                    [outcomes[m, s] for s in SEEDS], [outcomes[ref, s] for s in SEEDS], within
                ),
            }
        )
    for a, b in combinations(SEEDS, 2):
        compare("A0", a, "A0", b)
    return paired, stable


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path("runs/face-long/results"))
    parser.add_argument("--data", type=Path, default=Path("data/face-pilot-v1"))
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    paired, stable = run(args)
    args.output.mkdir(parents=True, exist_ok=True)
    for name, rows in [("development_errors", paired), ("development_consistency", stable)]:
        with (args.output / f"{name}.csv").open("x", encoding="utf-8", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator="\n")
            writer.writeheader()
            writer.writerows(rows)


if __name__ == "__main__":
    main()
