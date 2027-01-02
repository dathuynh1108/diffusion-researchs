"""Initial negative-logit redistribution on the DigiFace training photos.

For each photo, mass is 1 - p(true) and q is softmax over rivals only.
Conditional summaries weight photos equally. The grad_* summaries weight
each rival by mass*q, proportional to the CE derivative on its negative
cosine. This excludes the true angular derivative and all feature Jacobians.
"""

import argparse
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F

from . import image_train, margin_digi, margin_geometry, metric_study


def _tables(centers):
    margins = margin_geometry.tables(centers)
    margins["reverse_direct"] = 1 - margins["direct"]
    margins["reverse_degree"] = 1 - margins["degree"]
    return {k: torch.from_numpy(v) for k, v in margins.items()}


def _distribution(cosine, labels, table):
    logits = margin_geometry.relative_logits(cosine, labels, table)
    logits.scatter_(1, labels[:, None], -torch.inf)
    log_sum = logits.logsumexp(1)
    return F.softplus(log_sum), log_sum.sigmoid(), logits.softmax(1)


def _rank(table):
    """Convert the uniform 0.4 to 0.6 radian table back to rival midranks."""
    return ((table - margin_geometry.BASE) / margin_geometry.RADIUS + 1) / 2


def _batch(cosine, labels, tables, log_degree):
    fixed = _distribution(cosine, labels, tables["fixed"])
    q0 = fixed[2]
    original = q0.argmax(1)
    degree = _rank(tables["degree"][labels])
    direct = _rank(tables["direct"][labels])
    two = _rank(tables["two"][labels])
    for method, table in tables.items():
        ce, mass, q = (
            fixed if method == "fixed" else _distribution(cosine, labels, table)
        )
        angles = table[labels]
        p = mass[:, None] * q
        yield (
            method,
            {
                "ce": ce,
                "negative_mass": mass,
                "conditional_margin": (q * angles).sum(1),
                "margin_under_fixed": (q0 * angles).sum(1),
                "top1_change": (q.argmax(1) != original),
                "conditional_tv": (q - q0).abs().sum(1) / 2,
                "conditional_degree_rank": (q * degree).sum(1),
                "grad_log_degree": p @ log_degree,
                "grad_degree_rank": (p * degree).sum(1),
                "grad_top_degree_decile": (p * (degree >= 0.9)).sum(1),
                "grad_direct_rank": (p * direct).sum(1),
                "grad_two_rank": (p * two).sum(1),
                "grad_photo_cosine": (p * cosine).sum(1),
                "grad_fixed_top1": p.gather(1, original[:, None]).flatten(),
            },
        )


@torch.inference_mode()
def measure(centers, photos, chunk=256):
    if (
        photos.ndim != 3
        or (len(photos), photos.shape[-1]) != centers.shape
        or chunk <= 0
    ):
        raise ValueError("Expected aligned class prototypes and training photos")
    tables = _tables(centers)
    _, _, degree = margin_geometry.geometry(centers)
    log_degree = torch.from_numpy(np.log(degree)).float()
    weights = F.normalize(torch.from_numpy(centers).float())
    x = photos.flatten(0, 1)
    y = torch.arange(len(centers)).repeat_interleave(photos.shape[1])
    sums = {method: defaultdict(float) for method in tables}
    for features, labels in zip(x.split(chunk), y.split(chunk), strict=True):
        cosine = F.linear(F.normalize(features), weights)
        for method, columns in _batch(cosine, labels, tables, log_degree):
            for name, values in columns.items():
                sums[method][name] += values.sum(dtype=torch.float64).item()
    for method, totals in sums.items():
        if not np.isfinite(list(totals.values())).all() or totals["negative_mass"] <= 0:
            raise FloatingPointError(
                "Expected finite diagnostics and positive negative mass"
            )
        yield {
            "method": method,
            "photos": len(x),
            **{
                k: v / (totals["negative_mass"] if k.startswith("grad_") else len(x))
                for k, v in totals.items()
            },
        }


def run(runs: Path, out: Path):
    if out.exists():
        raise FileExistsError(out)
    rows = []
    for seed in image_train.SEEDS:
        _, centers, photos = margin_digi._inputs(runs, seed)
        rows.extend({"seed": seed, **r} for r in measure(centers, photos))
        print(seed, flush=True)
    for method in dict.fromkeys(r["method"] for r in rows):
        group = [r for r in rows if r["method"] == method]
        means = {
            k: np.mean([r[k] for r in group])
            for k in group[0]
            if k not in ("seed", "method", "photos")
        }
        rows.append(
            {"seed": "mean", "method": method, "photos": group[0]["photos"], **means}
        )
    out.mkdir(parents=True)
    metric_study._save(out / "mass.csv", rows)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--runs", type=Path, default=Path("runs"))
    parser.add_argument("--out", type=Path, default=Path("runs/quality/margin-mass"))
    torch.set_num_threads(1)
    run(**vars(parser.parse_args()))
