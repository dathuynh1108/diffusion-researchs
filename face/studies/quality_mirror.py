"""Encode disagreement with a horizontal flip in a single unit descriptor."""

from pathlib import Path

import numpy as np

from . import quality_alignment as align


def least_axis(train):
    """Use the uncentered second moment. Disambiguate sign deterministically."""
    x = np.asarray(train, dtype=np.float64)
    if x.ndim != 3 or not np.allclose(np.linalg.norm(x, axis=-1), 1, atol=1e-6, rtol=0):
        raise ValueError("Expected unit training rows")
    rows = x.reshape(-1, x.shape[-1])
    _, u = np.linalg.eigh(rows.T @ rows / len(rows))
    pole = u[:, 0]
    return pole * np.sign(pole[np.abs(pole).argmax()])


def axis(runs, seed):
    rows = np.load(
        Path(runs) / "graph_full/fit" / f"seed-{seed}.npy", allow_pickle=False
    )
    if rows.shape != (1400, 32, 512):
        raise ValueError("Unexpected A0 training inventory")
    return least_axis(rows)


def geometry(x, flip):
    x, flip = align._panels([x, flip])
    c = (align._unit(x) + align._unit(flip)) / 2
    r = np.minimum(1, np.linalg.norm(c, axis=-1, keepdims=True))
    if np.min(r) < 1e-8:
        raise ValueError("Antipodal mirror pair")
    return c / r, r


def lift(d, b, u):
    if (
        u.shape != (d.shape[-1],)
        or abs(np.linalg.norm(u) - 1) > 1e-6
        or np.min(b) <= 0
        or np.max(b) > 1
    ):
        raise ValueError("Expected unit axis and positive weights at most one")
    return align._unit(b * d + np.sqrt(1 - b * b) * u)


def encode(x, flip, u):
    d, r = geometry(x, flip)
    return lift(d, 0.5 * r**2, u)


def variants(x, flip, u):
    """Unit vectors have scale one. Nonunit controls use unclipped inner products."""
    d, r = geometry(x, flip)
    rng = np.random.default_rng(2317)
    random = align._unit(rng.normal(size=len(u)))
    b = 0.5 * r**2
    yield "single", align._unit(x), 1
    yield "scores", align.mean_scores([x, flip]), 1
    yield "cosine", d, 1
    yield "angular", lift(d, b, u), 1
    yield "fixed", lift(d, 0.5, u), 1
    yield "random", lift(d, b, random), 1
    yield "negative", lift(d, b, -u), 1
    yield "shuffled", lift(d, rng.permutation(b.ravel()).reshape(b.shape), u), 1
    yield "angle1", lift(d, 0.5 * r, u), 1
    yield "full", lift(d, r**2, u), 1
    yield "inverse", d / r, 8
    yield "power2", d / r**2, 8
