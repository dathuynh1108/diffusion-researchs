"""Check teacher.md §§2.1–2.2 on unflipped train and calibration embeddings.

Metrics are means over anchors, apart from KL quantiles and the upper tail share.
Draws are paired across arms and seeds, not independent identity samples.
"""

import argparse
import csv
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch

from ..graph import log_affinity, powers, transition
from .image_report import SEEDS, SHAPE

TRAIN_SHAPE = (1400, 32, 512)
BATCHES, OWNERS, VIEWS = 100, 16, 8
DEPTHS = (1, 2, 3, 4)


def _draws(shape, rng):
    for _ in range(BATCHES):
        owners = rng.choice(shape[0], OWNERS, replace=False)
        views = [rng.choice(shape[1], VIEWS, replace=False) for _ in owners]
        yield owners[:, None], np.stack(views)


def _ratio(prediction, target):
    # The only unsupported endpoints are the zero diagonals at depth one.
    absent = target == 0
    return prediction.masked_fill(absent, 1) / target.masked_fill(absent, 1)


def _kl(target, ratio):
    # The linear term sums to zero. Remove it before summing tiny divergences.
    return (target * (ratio - 1 - ratio.log())).sum(-1)


@torch.no_grad()
def bounds(batch):
    """Per-anchor FP64 results for a dense [owners, views, features] batch."""
    z = torch.as_tensor(batch, dtype=torch.float64)
    n, k, d = z.shape
    if n < 2 or k < 3:
        raise ValueError("Need at least two owners and three views")
    student = transition(log_affinity(z.reshape(n * k, d), 0.25))

    def within(matrix):
        return matrix.view(n, k, n, k).diagonal(dim1=0, dim2=2).movedim(-1, 0)

    a = within(student)
    p = a.sum(-1)
    log_p = p.log()
    width = log_p.amax(-1, keepdim=True) - log_p.amin(-1, keepdim=True)
    teacher = powers(a / p[..., None], DEPTHS)
    stayed = powers(a, DEPTHS)
    full = powers(student, DEPTHS)
    expected = log_p
    results = {}
    for t in DEPTHS:
        u = teacher[t]
        block = within(full[t])
        m, q = block.sum(-1), stayed[t].sum(-1)
        v = _ratio(block / m[..., None], u)
        kl = _kl(u, v)
        stay_kl = _kl(u, _ratio(stayed[t] / q[..., None], u))
        half = (u * (v - 1).square()).sum(-1) / 2
        lower = half / v.amax(-1).square()
        upper = half / v.amin(-1).square()
        log_weight = (m / q).log()
        mixture = log_weight + stay_kl
        path = m.log() - expected
        path_upper = log_weight + ((t - 1) * width).square() / 8
        # Conditioning on reentry adds a mixture component to the stay law.
        # S >= (q/m) S_stay implies C <= C_stay + log(m/q) <= path KL.
        checks = torch.stack(
            (
                q - m,
                m - 1,
                -kl,
                -stay_kl,
                lower - kl,
                kl - upper,
                kl - mixture,
                mixture - path,
                path - path_upper,
            )
        )
        if not (torch.isfinite(checks) & (checks <= 1e-12)).all():
            raise ArithmeticError(f"Invalid per-anchor bound at depth {t}")
        results[t] = {
            "p": p,
            "q": q,
            "m": m,
            "exit": 1 - q,
            "leak": 1 - m,
            "reentry": m - q,
            "reentry_share": (m - q) / m,
            "mass_nll": -m.log(),
            "conditional_kl": kl,
            "stay_kl": stay_kl,
            "v_half": half,
            "endpoint_lower": lower,
            "endpoint_upper": upper,
            "expected_log_w": expected,
            "path_kl": path,
            "path_upper": path_upper,
            "mixture_upper": mixture,
        }
        if t < DEPTHS[-1]:
            expected = expected + (u @ log_p[..., None]).squeeze(-1)
    return results


def _concentration(values):
    """Fraction of KL carried by the largest ceil(1%) of anchor observations."""
    ordered = np.sort(np.concatenate(values))
    n = (len(ordered) + 99) // 100
    total = ordered.sum()
    median, p90, p99 = np.quantile(ordered, (0.5, 0.9, 0.99))
    return {
        "kl_median": median,
        "kl_p90": p90,
        "kl_p99": p99,
        "kl_top1_share": ordered[-n:].sum() / total if total > 0 else None,
    }


def _summaries(z, shape, rng):
    if (
        z.shape != shape
        or z.dtype.kind != "f"
        or not np.allclose(np.linalg.norm(z, axis=-1), 1, rtol=0, atol=1e-6)
    ):
        raise ValueError(f"Expected finite unit embeddings of shape {shape}")
    means = {t: defaultdict(list) for t in DEPTHS}
    samples = defaultdict(list)
    for draw in _draws(shape, rng):
        for t, values in bounds(z[draw]).items():
            samples[t].append(values["conditional_kl"].numpy().ravel())
            for key, metric in values.items():
                means[t][key].append(metric.mean().item())
    for t, columns in means.items():
        metrics = {key: np.mean(column) for key, column in columns.items()}
        metrics.update(_concentration(samples[t]))
        yield dict(depth=t, batches=BATCHES, rows=BATCHES * OWNERS * VIEWS, **metrics)


def run(fit: Path, fit_a5: Path, embeddings: Path, out: Path):
    if out.exists():
        raise FileExistsError(out)
    rows = []
    for seed in SEEDS:
        for arm, folder in (("A0", fit), ("A5v2", fit_a5)):
            rng = np.random.default_rng(7812)
            train = np.load(
                folder / f"seed-{seed}.npy", allow_pickle=False, mmap_mode="r"
            )
            archive = embeddings / f"seed-{seed}" / f"{arm}.npz"
            with np.load(archive, allow_pickle=False) as data:
                val = data["val"]
            for split, z, shape in (("train", train, TRAIN_SHAPE), ("val", val, SHAPE)):
                for row in _summaries(z, shape, rng):
                    rows.append(dict(seed=seed, arm=arm, split=split, **row))
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("x", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for flag in ("--fit", "--fit-a5", "--embeddings", "--out"):
        parser.add_argument(flag, type=Path, required=True)
    args = parser.parse_args()
    torch.set_num_threads(1)
    run(**vars(args))


if __name__ == "__main__":
    main()
