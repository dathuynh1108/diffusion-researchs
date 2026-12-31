"""Frozen, numeric CFP cache only. Never persist per-photo or identity records."""

from dataclasses import dataclass
from pathlib import Path

import numpy as np


def unit(z):
    norm = np.linalg.norm(z, axis=-1, keepdims=True)
    if not np.isfinite(norm).all() or np.any(norm < 1e-10):
        raise ValueError("Expected finite nonzero directions")
    return z / norm


@dataclass(frozen=True)
class Panel:
    z: np.ndarray
    yaw: np.ndarray

    def __getitem__(self, key):
        return Panel(self.z[key], self.yaw[key])


def load(root: Path):
    blocks = sorted(root.glob("block-*.npz"))
    if [f.name for f in blocks] != [f"block-{i:04d}.npz" for i in range(55)]:
        raise ValueError("Expected 55 contiguous CFP blocks")
    pieces = {k: [] for k in ("labels", "slots", "angles", "cnn", "vit")}
    for path in blocks:
        with np.load(path, allow_pickle=False) as data:
            for key, arrays in pieces.items():
                arrays.append(data[key])
    data = {k: np.concatenate(seq) for k, seq in pieces.items()}
    idx = np.lexsort((data["slots"], data["labels"]))
    if not np.array_equal(
        data["labels"][idx], np.arange(1, 501).repeat(14)
    ) or not np.array_equal(data["slots"][idx], np.tile(np.arange(1, 15), 500)):
        raise ValueError("Unexpected CFP roster")
    keep = np.ones(500, dtype=bool)
    for name in ("cnn", "vit"):
        z = data[name][idx]
        if z.shape != (7000, 512) or not np.allclose(
            np.linalg.norm(z, axis=1), 1, atol=1e-5
        ):
            raise ValueError("Expected normalized CFP vectors")
        _, i, n = np.unique(z, axis=0, return_inverse=True, return_counts=True)
        keep &= (n[i.reshape(500, 14)] == 1).all(1)
    if keep.sum() != 474 or not np.isfinite(data["angles"]).all():
        raise ValueError("Unexpected inventory or angles")
    rng = np.random.default_rng(70261)
    rows = idx.reshape(500, 14)[rng.permutation(np.flatnonzero(keep))]
    cols = np.column_stack(
        (
            rng.permuted(np.tile(np.arange(10), (474, 1)), axis=1),
            rng.permuted(np.tile(np.arange(10, 14), (474, 1)), axis=1),
        )
    )
    rows = np.take_along_axis(rows, cols, axis=1)
    yaw = data["angles"][rows, 0].astype(float)
    return {k: Panel(unit(data[k][rows].astype(float)), yaw) for k in ("cnn", "vit")}


def kernels():
    bins = np.arange(12)
    gap = bins[:, None] - bins
    a = (np.abs(gap) == 1).astype(float)
    vals, vec = np.linalg.eigh(np.diag(a.sum(1)) - a)
    heat = (vec * np.exp(-vals)) @ vec.T
    ix = np.random.default_rng(6621).permutation(12)
    return {
        "bin": np.eye(12),
        "heat": heat,
        "shuffled": heat[np.ix_(ix, ix)],
        "gaussian": np.exp(-(gap**2) / 4),
    }


def centerings(fit: Panel, data: Panel):
    """Estimate each conditional location without calibration or test identities."""
    yield "global", unit(data.z - fit.z.mean(axis=(0, 1)))
    role = np.array([0] * 10 + [1] * 4)
    means = np.stack([fit.z[:, role == k].mean((0, 1)) for k in (0, 1)])
    yield "role", unit(data.z - means[role])

    def group(view):
        return np.floor((view.yaw + 90) / 15).astype(int).clip(0, 11)

    train_bins = group(fit).ravel()
    hot = np.eye(12)[train_bins]
    sums = hot.T @ fit.z.reshape(len(hot), -1)
    n = hot.sum(0)
    for key, w in kernels().items():
        mass = w @ n
        if key == "bin":
            observed = np.flatnonzero(n)
            closest = observed[np.abs(np.arange(len(n))[:, None] - observed).argmin(1)]
            table = sums[closest] / n[closest, None]
        else:
            table = (w @ sums) / mass[:, None]
        yield key, unit(data.z - table[group(data)])


def views(z, probe):
    if probe not in ("frontal", "profile"):
        raise ValueError("Unrecognized role")
    a, b = (z[:, left:right].swapaxes(0, 1) for left, right in [(0, 4), (10, 14)])
    q = a if probe == "frontal" else b
    # Axis order is draw, query position, owner, coordinate.
    return a, b, q[(np.arange(4)[:, None] + np.arange(1, 4)) % 4]


def scores(fit, data, probe):
    a, b, q = views(data.z, probe)
    x, y = (q @ v[:, None].swapaxes(-1, -2) for v in (a, b))
    c = (a * b).sum(-1)
    if (abs(c) > 1 - 1e-10).any():
        raise ValueError("Coincident or opposite references")
    cp = c[:, None, None, :]
    m = (x + y) / np.sqrt(2 + 2 * cp)
    d2 = (x - y) ** 2 / (2 - 2 * cp)
    s = m - 0.1 * cp
    metrics = {
        "M": m,
        "S": s,
        "F": s + d2,
        "S10": s + 0.1 * d2,
        "S50": s + 0.5 * d2,
        "D": m + d2,
        "max": np.maximum(x, y),
        "line": x + y + d2 - (1 + cp) / 2 - 1,
        "frontal75": (3 * x + y) / np.sqrt(10 + 6 * cp),
    }
    for name, z in centerings(fit, data):
        aa, bb, qq = views(z, probe)
        metrics[name] = qq @ unit(aa + bb)[:, None].swapaxes(-1, -2)
        if name == "role":
            metrics["role_F"] = (
                metrics[name]
                - 0.1 * (aa * bb).sum(-1)[:, None, None, :]
                + (qq @ unit(aa - bb)[:, None].swapaxes(-1, -2)) ** 2
            )
    return metrics, c
