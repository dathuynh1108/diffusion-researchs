"""Replay the selected mirror add_min rule by calibration agreement stratum.

Both the coefficient and each pooled calibration threshold come from the
published mirror study. The test labels are used only for auditing decisions.
"""

import argparse
import csv
from pathlib import Path

import numpy as np

from . import (
    image_train,
    image_verify,
    metric_study,
    quality_mirror,
    quality_mirror_study,
)
from . import quality_mirror_risk as risk


def _selected(path, seed):
    with (path / "screen.csv").open() as f:
        grid = [
            r
            for r in csv.DictReader(f)
            if int(r["seed"]) == seed and r["method"] == "add_min"
        ]
    (chosen,) = (r for r in grid if int(r["selected"]) == 1)
    best = min(grid, key=lambda r: (-float(r["val_log_tar"]), float(r["coefficient"])))
    if chosen != best:
        raise ValueError("Unexpected validation selection for add_min")
    with (path / "scores.csv").open() as f:
        (point,) = (
            r
            for r in csv.DictReader(f)
            if int(r["seed"]) == seed and r["method"] == "add_min"
        )
    return float(chosen["coefficient"]), point


def _counts(direction, radius, floor, coefficient, cuts, calibration):
    # Repeat the floating-point operations in mirror_study and additive_tail.
    unit = direction * radius / radius
    r = radius[..., 0]
    flags = (r < floor).astype(np.int8)
    views = r.shape[1]
    per_owner = flags.sum(axis=1)
    genuine = risk._pairs(views - per_owner, per_owner).sum(axis=1)
    impostors = risk._pairs(r.size - flags.sum(), flags.sum()) - genuine
    a, b = np.triu_indices(views, 1)
    tp = np.zeros((len(cuts), 3), dtype=np.int64)
    fa = np.zeros_like(tp)
    ties = np.zeros(len(cuts), dtype=np.int64)
    for start, block, positive in image_verify._blocks(unit / 2):
        stop = start + len(positive)
        q = r[start:stop]
        positive = 4 * positive + coefficient * (1 - np.minimum(q[:, a], q[:, b]))
        block *= 4
        block += coefficient * (1 - np.minimum(q.reshape(-1, 1), r[start:].ravel()))
        sources = flags[start:stop]
        same = sources[:, a] + sources[:, b]
        i, j = np.nonzero(block >= min(cuts))
        values = block[i, j]
        other = sources.ravel()[i] + flags[start:].ravel()[j]
        for k, cut in enumerate(cuts):
            tp[k] += np.bincount(same[positive > cut], minlength=3)
            fa[k] += np.bincount(other[values > cut], minlength=3)
            ties[k] += np.count_nonzero(values == cut)

    for k, (denom, cut) in enumerate(zip(risk.DENOMS, cuts, strict=True)):
        errors = fa[k].sum()
        budget = impostors.sum() // denom
        if calibration and not errors <= budget < errors + ties[k]:
            raise ValueError("Cut is not the first excluded calibration impostor")
        for name, g, n, hits, misses in (
            *zip(risk.STRATA, genuine, impostors, tp[k], fa[k], strict=True),
            ("all", genuine.sum(), impostors.sum(), tp[k].sum(), errors),
        ):
            yield {
                "images": r.size,
                "low_images": flags.sum(),
                "denominator": denom,
                "threshold": cut,
                "stratum": name,
                "genuine": g,
                "tp": hits,
                "tar": hits / g if g else "",
                "impostors": n,
                "fa": misses,
                "fmr": misses / n if n else "",
                "fa_share": misses / errors if errors else "",
            }


def evaluate(seed, val, test, coefficient, point):
    cuts = [float(point[f"threshold_{d}"]) for d in risk.DENOMS]
    if not np.isfinite([coefficient, *cuts]).all():
        raise ValueError("Non-finite scoring rule")
    cal = quality_mirror.geometry(*val)
    floor = np.quantile(cal[1], 0.10)
    for split, data in (("cal", cal), ("test", quality_mirror.geometry(*test))):
        for row in _counts(*data, floor, coefficient, cuts, split == "cal"):
            if split == "test" and row["stratum"] == "all":
                d = row["denominator"]
                if row["tar"] != float(point[f"tar_{d}"]) or row["fmr"] != float(
                    point[f"far_{d}"]
                ):
                    raise ValueError(
                        f"Pooled test counts disagree with scores.csv at seed {seed}, 1/{d}"
                    )
            yield {
                "seed": seed,
                "method": "add_min",
                "split": split,
                "coefficient": coefficient,
                "cal_q10": floor,
                **row,
            }


def run(runs: Path, mirror: Path, out: Path):
    if out.exists():
        raise FileExistsError(out)
    rows = []
    for seed in image_train.SEEDS:
        coefficient, point = _selected(mirror, seed)
        val, test = quality_mirror_study._data(runs, seed)
        rows.extend(evaluate(seed, val, test, coefficient, point))
        print(f"Verified seed {seed}", flush=True)
    summary = list(risk._summary(rows))
    out.mkdir(parents=True)
    metric_study._save(out / "rates.csv", rows)
    metric_study._save(out / "summary.csv", summary)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("runs", "mirror", "out"):
        parser.add_argument("--" + name, type=Path, required=True)
    run(**vars(parser.parse_args()))
