"""Re-estimate each enrolled column's ROC boundary on paired identity draws."""

import argparse
from pathlib import Path

import numpy as np
import torch

from ..artifacts import write_json
from . import axis_model, axis_panel
from .axis_audit import matrices
from .axis_study import changes
from .score import require


class ColumnTail:
    """For each template keep the highest wrong scores and their probe labels."""

    def __init__(self, n, limit=64):
        self.n = n
        self.limit = limit
        self.diags = []
        self.values = np.empty((n, 0))
        self.ids = np.empty((n, 0), dtype=np.intp)

    def add(self, x):
        n = self.n
        require(x.shape == (n, n) and np.isfinite(x).all(), "Expected finite square scores")
        width = min(self.limit, self.values.shape[1] + n - 1)
        values = np.empty((n, width))
        ids = np.empty_like(values, dtype=np.intp)
        for i in range(0, n, 128):
            s = slice(i, i + 128)
            block = np.hstack([x[:, s].T, self.values[s]])
            rows = np.arange(len(block))
            block[rows, rows + i] = -np.inf
            keep = np.argpartition(block, -width, axis=1)[:, -width:]
            values[s] = np.take_along_axis(block, keep, axis=1)
            old = keep >= n
            keep[old] = self.ids[s][np.nonzero(old)[0], keep[old] - n]
            ids[s] = keep
        self.values, self.ids = values, ids
        self.diags.append(x.diagonal().copy())

    def prepare(self):
        """Exclude perfect columns only if every genuine clears even the maximum impostor."""
        self.genuine = np.stack(self.diags, axis=1)
        self.active = np.flatnonzero(self.genuine.min(1) <= self.values.max(1))
        order = np.argsort(-self.values[self.active], axis=1)
        self.high = np.take_along_axis(self.values[self.active], order, axis=1)
        self.labels = np.take_along_axis(self.ids[self.active], order, axis=1)
        self.probes = self.genuine.shape[1]

    def accepts(self, w, far=1e-4):
        # Each copy of enrolled j has (n - w_j) different-label owners as impostors.
        require(len(w) == self.n and w.sum() == self.n and np.all(w >= 0), "Invalid roster")
        keep = np.ones_like(self.genuine, dtype=bool)
        budget = (far * ((self.n - w[self.active]) * self.probes)).astype(int)
        mass = np.cumsum(w[self.labels], axis=1)
        require(np.all((mass[:, -1] > budget) | (w[self.active] == 0)), "Insufficient column tail")
        ix = np.argmax(mass > budget[:, None], axis=1)
        cut = self.high[np.arange(len(ix)), ix]
        keep[self.active] = self.genuine[self.active] > cut[:, None]
        return keep.T


def run(output, device):
    if output.exists():
        raise FileExistsError(output)
    torch.set_num_threads(2)
    _, g, x = axis_panel.load()
    gallery = axis_model.gallery(x["mbf"], g)
    n = len(gallery.center)
    tables = {k: ColumnTail(n) for k in ("mean", "full")}
    for name, scores in matrices(gallery, device):
        if name in tables:
            tables[name].add(scores)
    for t in tables.values():
        t.prepare()

    def masks(w):
        return tables["full"].accepts(w), tables["mean"].accepts(w)

    ones = np.ones(n, dtype=int)
    full, mean = masks(ones)
    rng = np.random.default_rng(1443)
    samples = np.empty(4000)
    for i in range(len(samples)):
        w = np.bincount(rng.integers(n, size=n), minlength=n)
        a, b = masks(w)
        samples[i] = ((a.sum(0) - b.sum(0)) @ w) / a.size
    out = {
        "seed": 1443,
        "draws": len(samples),
        "labels": n,
        "queries": full.size,
        "mean_correct": int(mean.sum()),
        **changes(full, mean),
        "delta": float(full.mean() - mean.mean()),
        "interval_95": np.quantile(samples, [0.025, 0.975]).tolist(),
        "bootstrap_median": float(np.median(samples)),
    }
    print(out)
    output.parent.mkdir(exist_ok=True, parents=True)
    write_json(output, out)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    p.add_argument("--output", type=Path, default=Path("runs/face-local-v1/within.json"))
    run(**vars(p.parse_args()))
