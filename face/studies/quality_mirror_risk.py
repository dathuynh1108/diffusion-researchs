"""Exploratory mirror risk by zero, one or two low-agreement endpoints.

Calibration pools every image once for agreement and all impostors for the two
method-specific ROC cuts. All three strata share the frozen cuts at test time.
A zero denominator produces a blank rate, distinct from observing zero errors.
"""

import argparse
from collections import defaultdict
from math import comb
from pathlib import Path

import numpy as np

from . import (
    image_train,
    image_verify,
    metric_study,
    quality_mirror,
    quality_mirror_study,
)

METHODS = ("single", "cosine", "angular", "power2")
STRATA = ("neither", "one_low", "both_low")
DENOMS = (1000, 10000)


def _pairs(high, low):
    """Pair totals with zero, one and two low endpoints, respectively."""
    return np.array([high * (high - 1) // 2, high * low, low * (low - 1) // 2])


def _counts(z, low, cuts):
    """Count every strict acceptance, including scores deep below the ROC tail."""
    n, views, _ = z.shape
    if low.shape != (n, views) or low.dtype != bool:
        raise ValueError("Expected one Boolean flag per image")
    per_owner = low.sum(axis=1)
    genuine = _pairs(views - per_owner, per_owner).sum(axis=1)
    impostors = _pairs(low.size - low.sum(), low.sum()) - genuine
    if genuine.sum() != n * comb(views, 2) or impostors.sum() != comb(n, 2) * views**2:
        raise ArithmeticError("Invalid exposure counts")

    flags = low.astype(np.int8)
    a, b = np.triu_indices(views, 1)
    tp = np.zeros((len(cuts), 3), dtype=np.int64)
    fa = np.zeros_like(tp)
    minimum = min(cuts)
    for start, block, positive in image_verify._blocks(z):
        sources = flags[start : start + len(positive)]
        same = sources[:, a] + sources[:, b]
        i, j = np.nonzero(block > minimum)
        values = block[i, j]
        other = sources.ravel()[i] + flags[start:].ravel()[j]
        for k, cut in enumerate(cuts):
            tp[k] += np.bincount(same[positive > cut], minlength=3)
            fa[k] += np.bincount(other[values > cut], minlength=3)

    for k, (denom, cut) in enumerate(zip(DENOMS, cuts, strict=True)):
        for name, g, i, hits, errors in (
            *zip(STRATA, genuine, impostors, tp[k], fa[k], strict=True),
            ("all", genuine.sum(), impostors.sum(), tp[k].sum(), fa[k].sum()),
        ):
            yield {
                "denominator": denom,
                "threshold": cut,
                "stratum": name,
                "genuine": g,
                "tp": hits,
                "tar": hits / g if g else "",
                "impostors": i,
                "fa": errors,
                "fmr": errors / i if i else "",
                "fa_share": errors / fa[k].sum() if fa[k].sum() else "",
            }


def _scaled(z, scale):
    if scale == 1:
        return image_verify._panel(z, 5)
    if not np.isfinite(z).all() or np.linalg.norm(z, axis=2).max() >= scale:
        raise ValueError("Cannot guarantee unclipped scores")
    return z / scale


def evaluate(seed, val, test, axis):
    cal_r, test_r = (quality_mirror.geometry(*data)[1][..., 0] for data in (val, test))
    floor = np.quantile(cal_r, 0.10)
    variants = zip(
        quality_mirror.variants(*val, axis),
        quality_mirror.variants(*test, axis),
        strict=True,
    )
    for (name, x, scale), (label, y, factor) in variants:
        if (name, scale) != (label, factor):
            raise ValueError("Mismatched mirror variants")
        if name not in METHODS:
            continue
        x, y = _scaled(x, scale), _scaled(y, scale)
        cuts = image_verify._measure(x, np.ones((1, len(x)), dtype=np.int64))[0]
        for split, z, r in (("cal", x, cal_r), ("test", y, test_r)):
            low = r < floor
            for row in _counts(z, low, cuts):
                row["threshold"] *= scale**2
                yield {
                    "seed": seed,
                    "method": name,
                    "split": split,
                    "cal_q10": floor,
                    "images": r.size,
                    "low_images": int(low.sum()),
                    **row,
                }


def _summary(rows):
    """Keep pooled decision counts distinct from equal-seed averages of rates."""
    grouped = defaultdict(list)
    for row in rows:
        key = (row["method"], row["split"], row["denominator"], row["stratum"])
        grouped[key].append(row)
    for (method, split, denom, stratum), group in grouped.items():
        if sorted(r["seed"] for r in group) != list(image_train.SEEDS):
            raise ValueError("Expected exactly one row per seed and stratum")
        out = {
            "method": method,
            "split": split,
            "denominator": denom,
            "stratum": stratum,
            "seeds": len(group),
        }
        for key in ("images", "low_images", "genuine", "tp", "impostors", "fa"):
            out["sum_" + key] = sum(r[key] for r in group)
        for key in ("cal_q10", "tar", "fmr", "fa_share"):
            values = [r[key] for r in group]
            out["mean_" + key] = "" if "" in values else np.mean(values)
        yield out


def run(runs: Path, out: Path):
    if out.exists():
        raise FileExistsError(out)
    rows = []
    for seed in image_train.SEEDS:
        val, test = quality_mirror_study._data(runs, seed)
        rows.extend(evaluate(seed, val, test, quality_mirror.axis(runs, seed)))
        print(f"Audited seed {seed}", flush=True)
    summary = list(_summary(rows))
    out.mkdir(parents=True)
    metric_study._save(out / "rates.csv", rows)
    metric_study._save(out / "summary.csv", summary)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--runs", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    run(**vars(parser.parse_args()))
