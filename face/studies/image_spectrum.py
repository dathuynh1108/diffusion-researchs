"""Validation-only geometry of the final image embeddings, one row per seed and arm.

Population covariances use equal owner and image weights. Ranks of a zero
covariance are recorded as zero by convention. The within-variance fraction
is undefined (blank in CSV) if all normalized embeddings are identical.
"""

import argparse
import csv
from pathlib import Path

import numpy as np

from .image_report import ARMS, SEEDS, SHAPE


def _ranks(cov):
    """Participation ratio and entropy rank from normalized covariance eigenvalues."""
    if not np.trace(cov):
        return 0.0, 0.0
    values = np.linalg.eigvalsh(cov)
    positive = values[values > 0]
    p = positive / positive.sum()
    return float(1 / (p @ p)), float(np.exp(-(p @ np.log(p))))


def summarize(z):
    """Compute population moments for unit vectors [owners, views, dimension].

    within_rms pools distances to unnormalized owner means. owner_rms_sd
    measures variation across owners in their own RMS distances. Cosines
    average all unordered same-owner and different-owner image pairs.
    """
    x = np.asarray(z)
    if x.ndim != 3 or min(x.shape[:2]) < 2 or not x.shape[2] or x.dtype.kind != "f":
        raise ValueError("Expected floating vectors [owners,views,dimension]")
    n, k, d = x.shape
    x = x.astype(np.float64, copy=False)
    norms = np.linalg.norm(x, axis=-1, keepdims=True)
    if not np.allclose(norms, 1, rtol=0, atol=1e-6):
        raise ValueError("Expected finite unit embeddings")
    x = x / norms

    # Shift before averaging so constant rows give exactly zero residuals.
    residual = x - x[:, :1]
    shift = residual.mean(axis=1)
    means = x[:, 0] + shift
    residual -= shift[:, None]
    radii = np.sqrt(np.einsum("ijk,ijk->i", residual, residual) / k)
    flat = residual.reshape(n * k, d)
    within = flat.T @ flat / (n * k)
    centered = means - means[0]
    centered -= centered.mean(axis=0)
    between = centered.T @ centered / n
    total = within + between
    trace = float(np.trace(total))
    w, b = float(np.trace(within)), float(np.trace(between))
    pr, effective_rank = _ranks(total)
    between_pr, _ = _ranks(between)

    # For unit vectors E||mean_i||² = 1-w and ||global_mean||² = 1-w-b.
    # Remove diagonal terms before averaging over distinct views or owners.
    return {
        "owners": n,
        "views": k,
        "dimension": d,
        "constant": trace == 0,
        "constant_owners": int(np.count_nonzero(radii == 0)),
        "trace": trace,
        "participation_ratio": pr,
        "effective_rank": effective_rank,
        "within_trace": w,
        "within_fraction": w / trace if trace else None,
        "between_trace": b,
        "between_participation_ratio": between_pr,
        "same_cosine": float(np.clip(1 - k * w / (k - 1), -1, 1)),
        "different_cosine": float(np.clip(1 - w - n * b / (n - 1), -1, 1)),
        "within_rms": float(np.sqrt(w)),
        "owner_rms_mean": float(radii.mean()),
        "owner_rms_sd": float(radii.std()),
    }


def run(embeddings: Path, out: Path):
    """Load only val arrays, one export at a time. Require the complete study."""
    if out.exists():
        raise FileExistsError(out)
    rows = []
    for seed in SEEDS:
        for arm in ARMS:
            path = embeddings / f"seed-{seed}" / f"{arm}.npz"
            with np.load(path, allow_pickle=False) as data:
                val = data["val"]
                if val.shape != SHAPE:
                    raise ValueError(f"Expected validation embeddings of shape {SHAPE}")
                rows.append({"seed": seed, "arm": arm, **summarize(val)})
                del val
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("x", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--embeddings", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    run(**vars(parser.parse_args()))


if __name__ == "__main__":
    main()
