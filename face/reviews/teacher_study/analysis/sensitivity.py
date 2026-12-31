"""Post-hoc stability of pose signatures. Repeated partitions are clustered by owner."""

import argparse
from pathlib import Path

import numpy as np

from .benchmark import write
from .cfp import load, unit
from .geometry import residuals
from .side import arrange


def gram_parts(f, s, pole):
    out = []
    for i in range(4):
        for j in range(4):
            left, right = j % 2, 2 + j // 2
            a = residuals(s[:, [left, right]], f[:, i, None], pole)
            b = residuals(s[:, [1 - left, 5 - right]], f[:, i + 4, None], pole)
            even = a.mean(1) @ b.mean(1).T
            odd = (a[:, 1] - a[:, 0]) @ (b[:, 1] - b[:, 0]).T / 4
            out.append((even, odd))
    return np.mean(out, axis=0)


def run(panel):
    rows = []
    for model, data in panel.items():
        f, s, yaw = arrange(data[100:])
        pole = unit(data.z[:100, :10].mean((0, 1)))
        gram = gram_parts(f, s, pole)
        for minimum in (0, 15, 30, 45):
            ok = (abs(yaw) > minimum).all(1)
            n = ok.sum()
            if n < 2:
                continue
            rng = np.random.default_rng(9917)
            w = rng.multinomial(n, np.ones(n) / n, 3000).astype(float)
            for name, mat in zip(("even", "odd"), gram, strict=True):
                x = mat[ok][:, ok]
                d = x.diagonal()
                others = ((w @ x) * w).sum(1) - (w * w) @ d
                ci = w @ d / n - others / (n * n - (w * w).sum(1))
                lo, hi = np.quantile(ci, [0.025, 0.975])
                # A within-half random flip changes only the odd component.
                val = None
                if name == "odd":
                    signs = 2 * rng.integers(0, 2, size=(49999, n)) - 1
                    diff = d - (x.sum(0) - d) / (n - 1)
                    val = (
                        np.count_nonzero(abs(signs @ diff) >= abs(diff.sum()) - 1e-10)
                        + 1
                    ) / 50000
                rows.append(
                    {
                        "encoder": model,
                        "part": name,
                        "min_abs_yaw": minimum,
                        "n": n,
                        "delta": d.mean() - (x.sum() - d.sum()) / (n * (n - 1)),
                        "lo": lo,
                        "hi": hi,
                        "sign_flip_p": val,
                    }
                )
    return rows


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("cache", type=Path)
    p.add_argument("output", type=Path)
    args = p.parse_args()
    write(args.output / "sensitivity.csv", run(load(args.cache)))
