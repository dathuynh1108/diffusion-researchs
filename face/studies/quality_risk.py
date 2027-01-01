"""Exploratory audit of error redistribution at a fixed number of false accepts."""

import argparse
from math import comb
from pathlib import Path

import numpy as np

from . import (
    image_train,
    metric_study,
)
from . import quality_fusion as fusion
from . import quality_loss as loss
from . import quality_study as study


def counts(z, low):
    """Split all pair counts by presence of at least one low-agreement image."""
    n, v, _ = z.shape
    if low.shape != (n, v) or low.dtype != bool:
        raise ValueError("Expected a Boolean flag per image")
    if not np.isfinite(z).all() or np.linalg.norm(z, axis=2).max() >= 8:
        raise ValueError("Invalid score scale")
    high = (~low).sum(1)
    gh = int((high * (high - 1) // 2).sum())
    ih = comb(int(high.sum()), 2) - gh
    g, i = n * comb(v, 2), comb(n, 2) * v**2
    flags = low.ravel()
    positives = loss._positives(z / 8)
    negatives = loss._hard_negatives(z / 8, i // 1000 + 1)
    genuine = flags[positives.left] | flags[positives.right]
    impostor = flags[negatives.left] | flags[negatives.right]
    for d in (1000, 10000):
        cut = np.sort(negatives.value)[::-1][i // d]
        for name, mask, fa_mask, ng, ni in (
            ("low", genuine, impostor, g - gh, i - ih),
            ("other", ~genuine, ~impostor, gh, ih),
        ):
            tp = int(np.sum(positives.value[mask] > cut))
            fa = int(np.sum(negatives.value[fa_mask] > cut))
            yield {
                "denominator": d,
                "stratum": name,
                "threshold": 64 * cut,
                "genuine": ng,
                "impostors": ni,
                "tp": tp,
                "fa": fa,
                "tar": tp / ng if ng else "",
                "fmr": fa / ni if ni else "",
            }


def run(runs, out):
    rows = []
    maps = np.load(runs / "quality" / "maps" / "graph.npy", allow_pickle=False)
    for panel in study.RNG:
        xs, ys = zip(
            *(study.panel_data(runs, panel, s) for s in image_train.SEEDS), strict=True
        )
        _, r0 = fusion.consensus(fusion._encode(runs, xs, "graph"), maps)
        floor = np.quantile(r0, 0.1)
        z = fusion._encode(runs, ys, "graph")
        c, r = fusion.consensus(z, maps)
        low = r[..., 0] < floor
        for name, y in (
            ("graph_mean", fusion.align.mean_scores(z)),
            ("graph", c / r),
            ("inverse", c / r**2),
        ):
            for row in counts(y, low):
                rows.append(
                    dict(
                        panel=panel,
                        method=name,
                        cal_q10=floor,
                        low_images=int(low.sum()),
                        **row,
                    )
                )
    metric_study._save(out, rows)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--runs", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    run(**vars(parser.parse_args()))
