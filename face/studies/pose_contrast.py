"""Does matching the change across views outperform equal-count template means?"""

import argparse
from collections import defaultdict
from pathlib import Path

import numpy as np

from .connectivity_eval import _write
from .pose_data import ROOT, SEED, features, load
from .pose_path import data
from .pose_repeat import sample
from .pose_templates import unit
from .pose_turn import crops, encode, frozen_model, mbf_net, stats


def matrices(a, b, c, d):
    """Templates (a,b) and (c,d) have corresponding view roles."""
    m = (a + b) / 2
    n = (c + d) / 2
    v = (b - a) / 2
    w = (d - c) / 2
    mean = m @ n.T
    motion = v @ w.T
    corresponding = mean + motion
    if not np.allclose(corresponding, (a @ c.T + b @ d.T) / 2, atol=1e-12):
        raise ValueError("View decomposition mismatch")
    return {
        "mean": unit(m) @ unit(n).T,
        "mean_dot": mean,
        "difference": unit(v) @ unit(w).T,
        "aligned": corresponding,
        "swapped": mean - motion,
        "best_assignment": mean + abs(motion),
    }


def append(parts, task, scored):
    for name, matrix in scored.items():
        for ordered in (matrix, matrix.T):
            parts[task, name].append(stats(ordered))


def summarize(parts):
    for (task, method), blocks in parts.items():
        values = np.vstack(blocks)
        rank, same, other, margin = values.mean(0)
        ref = np.vstack(parts[task, "mean"])
        yield {
            "task": task,
            "method": method,
            "decisions": len(values),
            "correct": float(values[:, 0].sum()),
            "rank1": rank,
            "genuine": same,
            "other": other,
            "margin": margin,
            "gained": int((values[:, 0] > ref[:, 0]).sum()),
            "lost": int((values[:, 0] < ref[:, 0]).sum()),
        }


def fei(z):
    parts = defaultdict(list)
    for t in range(1, 5):
        append(parts, f"1_10_to_{t + 1}_{10 - t}", matrices(z[:, 0], z[:, 9], z[:, t], z[:, 9 - t]))
    return list(summarize(parts))


def series(z):
    parts = defaultdict(list)
    for t in range(1, 7):
        append(
            parts,
            "equal_pan",
            matrices(z[:, 0, 6 - t], z[:, 0, 6 + t], z[:, 1, 6 - t], z[:, 1, 6 + t]),
        )
        if t < 6:
            for s in (0, 1):
                append(
                    parts,
                    "different_pan",
                    matrices(z[:, s, 0], z[:, s, 12], z[:, 1 - s, 6 - t], z[:, 1 - s, 6 + t]),
                )
    return list(summarize(parts))


def cfp(z, groups):
    parts = defaultdict(list)
    draws = []
    for k in range(1, 21):
        people = [p for fold in sample(groups, SEED + k) for p in fold]
        f = np.stack([x[:2] for x, _ in people])
        p = np.stack([x[:2] for _, x in people])
        scored = matrices(z[f[:, 0]], z[p[:, 0]], z[f[:, 1]], z[p[:, 1]])
        one = defaultdict(list)
        append(parts, "cfp", scored)
        append(one, "cfp", scored)
        draws.extend({"draw": k, **r} for r in summarize(one))
    return list(summarize(parts)), draws


def run(output):
    if output.exists():
        raise FileExistsError(output)
    images = crops()
    info, _, _, groups = load()
    rows = []
    repeats = []
    for name, folder, net, device in (
        ("MBF", "fei_data", mbf_net()[0], "cpu"),
        ("A0_frozen", "fei_local", frozen_model(), "cuda"),
    ):
        turns = unit(encode(images, net, device).astype(np.float64)).reshape(15, 2, 13, 512)
        face = data(ROOT / folder)[0]
        pair_scores, draws = cfp(unit(features(name, info).astype(np.float64)), groups)
        for dataset, results in [
            ("FEI", fei(face)),
            ("Pointing04", series(turns)),
            ("CFP", pair_scores),
        ]:
            rows.extend({"model": name, "dataset": dataset, **r} for r in results)
        repeats.extend({"model": name, **r} for r in draws)
    output.mkdir(parents=True)
    _write(output / "summary.csv", rows)
    _write(output / "draws.csv", repeats)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--output", type=Path, default=ROOT / "contrast")
    run(**vars(p.parse_args()))
