"""Development-only transfer of MUCT within-identity eigenspaces across people."""

import argparse
from pathlib import Path

import numpy as np

from . import image_train, metric_head, metric_study, pose_shared
from .quality_alignment import _unit

RANKS = (8, 32)
DRAWS = 99
RNG = 7931
METRICS = (
    "overlap",
    "within",
    "between",
    "within_minus_between",
    "residual",
    "original_overlap",
    "original_within",
    "original_between",
)


def _load(path):
    """Memory-map the combined file and index only the 138 development rows."""
    x = np.load(path, allow_pickle=False, mmap_mode="r")
    if (
        x.shape not in ((276, 2, 5, 512), (276, 10, 512))
        or x.dtype != np.float32
        or not x.flags.c_contiguous
    ):
        raise ValueError("Unexpected MUCT array")
    split = pose_shared._development(x.reshape(276, 10, 512))
    for block in split:
        if not np.allclose(np.linalg.norm(block, axis=-1), 1, rtol=0, atol=1e-6):
            raise ValueError("Expected unit development embeddings")
    return tuple(_unit(block) for block in split)


def _scatter(x):
    """Centered total = within + between. Remove condition means within W."""
    n, views, variants, _ = x.shape
    centered = x - x.mean((0, 1, 2))
    total = metric_head._gram(centered)
    between = views * variants * metric_head._gram(centered.mean((1, 2)))
    within = total - between
    shared = n * metric_head._gram(centered.mean(0))
    return {
        "within": within,
        "between": between,
        "total": total,
        "residual": within - shared,
    }


def _shuffle(x, total, order):
    """Keep original and flip paired. Within each condition permute owners."""
    _n, views, variants, _ = x.shape
    means = x.mean(2)[order, np.arange(views)].mean(1)
    between = views * variants * metric_head._gram(means - means.mean(0))
    return total - between


def _basis(s):
    _, v = np.linalg.eigh(s)
    return v[:, -max(RANKS) :][:, ::-1]


def _overlap(u, v):
    # Mean squared principal cosine = tr(P_U P_V) / rank.
    block = np.square(u.T @ v).cumsum(0).cumsum(1)
    i = np.array(RANKS) - 1
    return block[i, i] / np.array(RANKS)


def _shares(u, s):
    # Cumulative fractions of validation variance captured by fit directions.
    trace = np.trace(s)
    if not np.isfinite(trace) or trace <= 0:
        raise ValueError("Expected positive validation scatter")
    mass = (u * (s @ u)).sum(0).cumsum() / trace
    return mass[np.array(RANKS) - 1]


def _measure(u, v, val, original):
    within = _shares(u, val["within"])
    between = _shares(u, val["between"])
    raw, raw_basis = original
    return np.column_stack(
        (
            _overlap(u, v),
            within,
            between,
            within - between,
            _shares(u, val["residual"]),
            _overlap(u, raw_basis),
            _shares(u, raw["within"]),
            _shares(u, raw["between"]),
        )
    )


def _orders(rng, x):
    n, v = x.shape[:2]
    return rng.permuted(np.broadcast_to(np.arange(n)[:, None], (n, v)), axis=0)


def compare(fit, validation, original, draws):
    """Only overlap uses two refitted bases. Variance targets always use true labels."""
    train, val = _scatter(fit), _scatter(validation)
    results = {
        key: _measure(_basis(train[key]), _basis(val[key]), val, original)
        for key in ("within", "total", "between", "residual")
    }
    rng = np.random.default_rng(RNG)
    null = []
    for _ in range(draws):
        w = _shuffle(fit, train["total"], _orders(rng, fit))
        other = _shuffle(validation, val["total"], _orders(rng, validation))
        null.append(_measure(_basis(w), _basis(other), val, original))
    return results, np.stack(null)


def _rows(mode, seed, results, null):
    controls = {
        "shuffle_mean": null.mean(0),
        "shuffle_q025": np.quantile(null, 0.025, axis=0),
        "shuffle_q975": np.quantile(null, 0.975, axis=0),
    }
    for name, values in (results | controls).items():
        for rank, row in zip(RANKS, values, strict=True):
            yield {
                "mode": mode,
                "seed": seed,
                "basis": name,
                "rank": rank,
                "draws": len(null),
                **dict(zip(METRICS, row, strict=True)),
            }


def run(runs: Path, out: Path, draws=DRAWS):
    if out.exists():
        raise FileExistsError(out)
    if draws < 1:
        raise ValueError("Expected positive permutation count")
    rows = []
    sequence = {"original": [], "augmented": []}
    for seed in image_train.SEEDS:
        raw = _load(runs / "multiview" / "a0" / f"seed-{seed}.npy")
        mirror = _load(runs / "quality" / f"muct-flip-{seed}.npy")
        arrays = [np.stack(pair, axis=2) for pair in zip(raw, mirror, strict=True)]
        original = _scatter(arrays[1][:, :, :1])
        target = original, _basis(original["within"])
        for mode, count in (("original", 1), ("augmented", 2)):
            train, val = [x[:, :, :count] for x in arrays]
            result, null = compare(train, val, target, draws)
            sequence[mode].append((result, null))
            rows.extend(_rows(mode, seed, result, null))
            print(seed, mode, flush=True)
    for mode, replications in sequence.items():
        results, nulls = zip(*replications, strict=True)
        means = {k: np.mean([s[k] for s in results], axis=0) for k in results[0]}
        # Identical permutations for every seed. Average each draw before quantiles.
        rows.extend(_rows(mode, "mean", means, np.mean(nulls, axis=0)))
    out.mkdir(parents=True)
    metric_study._save(out / "validation.csv", rows)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--runs", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--draws", type=int, default=DRAWS)
    run(**vars(parser.parse_args()))
