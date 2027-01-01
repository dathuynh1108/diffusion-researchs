"""Frozen CFP diagnostic for the hard A7 teacher. CPU only, no model fitting.

The sign of p-q refers to a directed student logit before the batch average
and loss multiplier. A shared cosine receives both directed coefficients.
Conditional bootstrap intervals resample owners after averaging subsets.
"""

import argparse
from itertools import combinations
from pathlib import Path

import numpy as np
import torch

from .. import experiments, graph, losses
from ..reviews.teacher_study.analysis import benchmark, cfp

BATCH = 16
REPS = 2000


def _config():
    path = Path(__file__).resolve().parents[1] / "configs/pilot.json"
    cfg = experiments.resolve(experiments.read_config(path), "A7", 42)
    g = cfg["graph"]
    if (
        g["mode"] != "direct"
        or g["epsilon"] != 0.25
        or any(g[key] for key in ("alpha", "gamma", "lazy", "self_loops"))
        or experiments.scales(g) != ([2, 3, 4], [1 / 3] * 3)
        or (cfg["train"]["p"], cfg["train"]["k"]) != (BATCH, 8)
    ):
        raise ValueError("Expected the hard non-lazy 16x8 pilot A7")
    return g


def _subsets():
    """Balance ten frontal slots over 15 draws: six uses per slot, two per pair.

    Index the slots by the edges of K5. Choose the five stars, then the ten
    triangles each augmented by its disjoint edge. Keep all four profiles.
    """
    edges = list(combinations(range(5), 2))
    for vertex in range(5):
        yield [i for i, e in enumerate(edges) if vertex in e] + list(range(10, 14))
    for triangle in combinations(range(5), 3):
        yield [
            i for i, (a, b) in enumerate(edges) if (a in triangle) == (b in triangle)
        ] + list(range(10, 14))


def _walk(z, cfg):
    """Use the training kernels, conditioning each teacher power before mixing."""
    n, k, d = z.shape
    labels = torch.arange(n).repeat_interleave(k)
    same = labels[:, None] == labels[None, :]
    eye = torch.eye(n * k, dtype=torch.bool)
    logits = graph.log_affinity(z.reshape(-1, d), cfg["epsilon"])
    p = graph.transition(logits)
    rho = graph.teacher_transition(logits, same, gamma=cfg["gamma"])
    if (p[same & ~eye] <= losses._FLOOR).any():
        raise ValueError("A log floor would change the p-q derivative")
    steps, weights = experiments.scales(cfg)
    walks = graph.powers(rho, steps)
    q = torch.zeros_like(rho)
    for t, weight in zip(steps, weights, strict=True):
        outside = walks[t].masked_fill(eye, 0)
        mass = outside.sum(1, keepdim=True)
        if (mass <= losses._FLOOR).any():
            raise ValueError("Inactive A7 anchors")
        q += weight * outside / mass
    return p, rho, q


@torch.no_grad()
def _batch(z, frontal, cfg):
    n, k, _ = z.shape
    p, rho, q = (
        a.reshape(n, k, n, k).diagonal(dim1=0, dim2=2).movedim(-1, 0)
        for a in _walk(z, cfg)
    )
    f = torch.arange(k) < frontal
    cross = f[:, None] != f[None, :]
    u = cross.double().sum(1).expand(n, -1) / (k - 1)
    pc, rc, qc = ((a * cross).sum(2) for a in (p, rho, q))
    per_anchor = {
        "uniform_cross": u,
        "rho_cross": rc,
        "q_cross": qc,
        "rho_minus_uniform": rc - u,
        "q_minus_uniform": qc - u,
        "q_minus_rho": qc - rc,
        "p_true": p.sum(2),
        "p_cross": pc,
        "p_minus_q_cross": pc - qc,
        "p_minus_rho_cross": pc - rc,
        "p_minus_q_within_view": p.sum(2) - 1 - (pc - qc),
    }
    result = {}
    for name, anchors in (("all", torch.ones_like(f)), ("frontal", f), ("profile", ~f)):
        for metric, rows in per_anchor.items():
            result[name, metric] = rows[:, anchors].mean(1).numpy()
        mask = cross & anchors[:, None]
        for key, diff in (("p", p - q), ("rho", rho - q)):
            result[name, key + "_lt_q_edge_share"] = (
                (diff[:, mask] < 0).double().mean(1).numpy()
            )
    delta = p - q
    result["all", "symmetric_negative_share"] = (
        ((delta + delta.transpose(1, 2))[:, cross] < 0).double().mean(1).numpy()
    )
    return result


def _owners(x, subsets, cfg):
    n = len(x)
    if n < BATCH or x.ndim != 3 or x.shape[1] != 14:
        raise ValueError(
            "Expected at least 16 owners with 10 frontal and 4 profile rows"
        )
    order = np.random.default_rng(7864).permutation(n)
    result = {}
    for start in range(0, n, BATCH):
        # Fill the final negative pool from the head of the permutation.
        # Only the remaining owners contribute anchor statistics.
        rows = order[np.arange(start, start + BATCH) % n]
        used = min(n - start, BATCH)
        z = torch.as_tensor(x[rows], dtype=torch.float64, device="cpu")
        for subset in subsets:
            for key, value in _batch(z[:, subset], len(subset) - 4, cfg).items():
                if key not in result:
                    result[key] = np.zeros(n)
                result[key][rows[:used]] += value[:used] / len(subsets)
    return result


def run(cache: Path, out: Path):
    cfg = _config()
    panels = cfp.load(cache)
    yaw = panels["cnn"].yaw
    if yaw.shape != (474, 14) or not np.array_equal(yaw, panels["vit"].yaw):
        raise ValueError("Unexpected shared CFP inventory")
    labels = []
    for name, angles in (("frontal", yaw[:, :10]), ("profile", yaw[:, 10:])):
        labels.append(
            {
                "role": name,
                "images": angles.size,
                "median_abs_yaw": np.median(abs(angles)),
                "fraction_abs_yaw_ge45": (abs(angles) >= 45).mean(),
            }
        )
    n = len(yaw)
    w = np.random.default_rng(7865).multinomial(n, np.full(n, 1 / n), size=REPS) / n
    rows = []
    for encoder, panel in panels.items():
        for layout, subsets in (
            ("10F4P", [list(range(14))]),
            ("4F4P", list(_subsets())),
        ):
            stats = _owners(panel.z, subsets, cfg)
            samples = w @ np.column_stack(list(stats.values()))
            for (anchor, metric), values, draws in zip(
                stats, stats.values(), samples.T, strict=True
            ):
                low, high = np.quantile(draws, [0.025, 0.975])
                rows.append(
                    {
                        "encoder": encoder,
                        "layout": layout,
                        "anchor": anchor,
                        "owners": n,
                        "subsets": len(subsets),
                        "draws": REPS,
                        "metric": metric,
                        "mean": values.mean(),
                        "low": low,
                        "high": high,
                    }
                )
    benchmark.write(out / "roles.csv", labels)
    benchmark.write(out / "mass.csv", rows)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cache", required=True, type=Path)
    parser.add_argument("--out", required=True, type=Path)
    args = parser.parse_args()
    torch.set_num_threads(2)
    run(args.cache, args.out)
