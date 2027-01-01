"""Four-fold LFW owner holdout for compact cosine repeatability."""

import argparse
from pathlib import Path

import numpy as np

from .benchmark import write
from .cfp import unit
from .compact_head import CompactHead
from .compact_teacher import flatten, moments, solve, whitening
from .single_data import training

WIDTHS = (64, 128, 256)
METHODS = ("two", "two_move", "mix", "mix_move")


def folds(groups):
    """Partition owners independently within each shot count, aligned across encoders."""
    rng = np.random.default_rng(9300)
    parts = [np.array_split(rng.permutation(len(x)), 4) for x in groups]
    for indices in zip(*parts, strict=True):
        train = []
        held = []
        for x, test in zip(groups, indices, strict=True):
            train.append(np.delete(x, test, axis=0))
            held.append(x[test])
        yield train, held


def measure(vectors, owners):
    """Pool unordered image pairs across all shot groups, excluding self-pairs."""
    x = unit(np.asarray(vectors, dtype=np.float64))
    gram = x @ x.T
    i, j = np.triu_indices(len(x), k=1)
    same = owners[i] == owners[j]
    similarities = gram[i, j]
    if not same.any() or same.all():
        raise ValueError("Need both genuine and impostor pairs")
    return {
        "genuine": int(same.sum()),
        "impostors": int((~same).sum()),
        "mean_genuine": float(similarities[same].mean()),
        "impostor_rms": float(np.sqrt(np.mean(similarities[~same] ** 2))),
    }


def diagnostic(groups, encoder, widths=WIDTHS):
    for fold, (train, held) in enumerate(folds(groups)):
        fit = moments(train)
        x = flatten(held)
        shots = np.concatenate([np.full(len(g), g.shape[1]) for g in held])
        owners = np.repeat(np.arange(len(shots)), shots)
        d = x.shape[-1]
        info = {
            "encoder": encoder,
            "fold": fold,
            "train_owners": sum(map(len, train)),
            "held_owners": len(shots),
            "images": len(x),
            "rank": fit.rank,
        }
        yield dict(**info, k=d, method="raw", strength=0.0, **measure(x, owners))
        for k in widths:
            for label, strength in (("plain", 0.0), ("rank", fit.strength(k))):
                scale = whitening(fit.total, strength)
                for name in METHODS:
                    matrix = solve(fit.graphs[name], scale, k)
                    z = CompactHead(matrix, np.zeros(d)).encode(x)
                    yield dict(
                        **info,
                        k=k,
                        method=f"{name}_{label}",
                        strength=strength,
                        **measure(z, owners),
                    )


def run(lfw: Path, out: Path):
    rows = []
    for encoder, panel in training(lfw).items():
        rows.extend(diagnostic(panel[1:], encoder))
    write(out / "diagnostic.csv", rows)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--lfw", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    run(args.lfw, args.out)
