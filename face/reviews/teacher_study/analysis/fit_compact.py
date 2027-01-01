"""Fit and save a compact projection from training images alone."""

import argparse
from pathlib import Path

import numpy as np

from .compact_head import CompactHead
from .compact_teacher import moments, solve, whitening
from .single_data import training


def fit_head(groups, k, graph, normalize=False):
    """Groups exclude singletons. No calibration images are needed."""
    fit = moments(groups)
    scale = whitening(fit.total, fit.strength(k) if normalize else 0)
    matrix = solve(fit.graphs[graph], scale, k)
    return CompactHead(matrix, np.zeros(len(matrix)))


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("lfw", type=Path)
    p.add_argument("output", type=Path)
    p.add_argument("--encoder", required=True, choices=("cnn", "vit"))
    p.add_argument("--width", type=int, choices=(64, 128, 256), default=128)
    p.add_argument(
        "--graph",
        choices=("two", "two_move", "mix_move", "uniform"),
        default="two_move",
    )
    p.add_argument(
        "--rank", action="store_true", help="Use effective-rank normalization"
    )
    args = p.parse_args()
    groups = training(args.lfw)[args.encoder][1:]
    model = fit_head(groups, args.width, args.graph, args.rank)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    model.save(args.output)


if __name__ == "__main__":
    main()
