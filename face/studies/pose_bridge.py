"""Trace matched H2 and H3 support in FEI. Ground truth only for decomposing paths."""

import argparse
from pathlib import Path

import numpy as np

from .connectivity import TEMPERATURE, edges
from .connectivity_eval import _write
from .pose_data import ROOT, SEED
from .pose_fei_graph import GALLERIES, cutoff, load
from .score import require


def trace(z, side, pair):
    """Hold both profile probes and all frontal targets in the graph on either side."""
    n = len(z)
    x = np.concatenate([z[:, 0], z[:, 9], z[:, 10]])
    ref = z[:, np.subtract(pair, 1)].reshape(2 * n, -1)
    w, g, _ = edges(x, ref, 30)
    d = w.sum(1)
    r = w.sum(0) + g.sum(1)
    a = w / np.sqrt(np.outer(d, r))
    b = g / np.sqrt(np.outer(r, r))
    left = a[side * n : (side + 1) * n]
    right = a[2 * n :]
    match = np.repeat(np.eye(n, dtype=bool), 2, axis=1)
    u, v = left * match, right * match
    # Keeping both references of the target person partitions contributions
    # to the genuine score exactly, without re-normalizing the walk.
    result = {}
    for name, all_score, own in (
        ("h2_sym", left @ right.T, (u * v).sum(1)),
        ("sym_a0", left @ b @ right.T, ((u @ b) * v).sum(1)),
    ):
        genuine = all_score.diagonal()
        share = np.divide(own, genuine, out=np.zeros_like(own), where=genuine > 0)
        require((share <= 1 + 1e-10).all(), "Invalid path share")
        other = all_score[~np.eye(n, dtype=bool)].reshape(n, n - 1)
        result[name] = (genuine, other, share)
    # For same-side views the first slot is closer to the probe's nominal pose.
    # Decompose the target-specific part only. There are no self-loops.
    first = np.arange(n) * 2
    ix = np.arange(n)
    fw = u[ix, first] * b[first, first + 1] * v[ix, first + 1]
    bw = u[ix, first + 1] * b[first + 1, first] * v[ix, first]
    require(np.allclose(fw + bw, own, atol=1e-14), "Missing within-identity contributions")
    result["order"] = np.divide(fw, fw + bw, out=np.full(n, 0.5), where=(fw + bw) > 0)
    # A symmetric bridge edge and both reference-degree factors cancel in
    # the ratio of forward and reverse contributions along the same edge.
    delta = ref[::2] - ref[1::2]
    probe_delta = (x[side * n : (side + 1) * n] * delta).sum(1)
    target_delta = -(x[2 * n :] * delta).sum(1)
    active = (fw > 0) & (bw > 0)
    pair_order = 1 / (1 + np.exp(-(probe_delta + target_delta) / TEMPERATURE))
    require(
        np.allclose(pair_order[active], result["order"][active], atol=1e-10, rtol=0),
        "Unexpected path odds",
    )
    result["components"] = np.stack([probe_delta, target_delta, active], axis=1)
    return result


def measure(z):
    folds = np.random.default_rng(SEED).permutation(len(z)).reshape(5, -1)
    rows = []
    for roster in (*GALLERIES, "same_side", "opposite_side"):
        scores = []
        for ids in folds:
            for side in (0, 1):
                slot = 1 - side if roster == "opposite_side" else side
                pair = GALLERIES.get(roster, ((2, 4), (9, 7))[slot])
                scores.append(trace(z[ids], side, pair))
        for method in ("h2_sym", "sym_a0"):
            for i in range(5):
                train = np.concatenate(
                    [r[method][1].ravel() for j, r in enumerate(scores) if j // 2 != i]
                )
                threshold = cutoff(train)
                same, other, share = (
                    np.concatenate(parts)
                    for parts in zip(scores[2 * i][method], scores[2 * i + 1][method], strict=True)
                )
                order = np.concatenate([s["order"] for s in scores[2 * i : 2 * i + 2]])
                probe, target, active = np.concatenate(
                    [s["components"] for s in scores[2 * i : 2 * i + 2]]
                ).T
                test_order = method == "sym_a0" and roster.endswith("_side")
                rows.append(
                    {
                        "roster": roster,
                        "method": method,
                        "fold": i + 1,
                        "threshold": threshold,
                        "genuine": len(same),
                        "impostor": other.size,
                        "true_accepts": int((same >= threshold).sum()),
                        "false_accepts": int((other >= threshold).sum()),
                        "tar": np.mean(same >= threshold),
                        "far": np.mean(other >= threshold),
                        "rank1": np.mean(same > other.max(1)),
                        "own_fraction": share.mean(),
                        "absent_own_path": int((share == 0).sum()),
                        "zero_score": int((same == 0).sum()),
                        "own_majority": int((share > 0.5).sum()),
                        "outer_first": float(order.mean()) if test_order else None,
                        "outer_first_wins": int((order > 0.5).sum()) if test_order else None,
                        "both_paths": int(active.sum()) if test_order else None,
                        "probe_prefers_outer": int((probe > 0).sum()) if test_order else None,
                        "target_prefers_inner": int((target > 0).sum()) if test_order else None,
                        "probe_cosine_delta": probe.mean() if test_order else None,
                        "target_cosine_delta": target.mean() if test_order else None,
                    }
                )
    return rows


def run(output):
    if output.exists():
        raise FileExistsError(output)
    panels = []
    for name, folder in (("MBF", "fei_data"), ("A0_frozen", "fei_local")):
        panels.extend({"model": name, **r} for r in measure(load(ROOT / folder)))
    totals = []
    keys = ("model", "roster", "method")
    for first in panels[::5]:
        group = [r for r in panels if all(r[k] == first[k] for k in keys)]
        require([r["fold"] for r in group] == list(range(1, 6)), "Missing bridge panels")
        totals.append(
            {
                **{k: first[k] for k in keys},
                **{
                    k: (sum(r[k] for r in group) if first[k] is not None else None)
                    for k in ("both_paths", "probe_prefers_outer", "target_prefers_inner")
                },
                **{
                    k: (np.mean([r[k] for r in group]) if first[k] is not None else None)
                    for k in ("probe_cosine_delta", "target_cosine_delta")
                },
                "outer_first": np.mean([r["outer_first"] for r in group])
                if first["outer_first"] is not None
                else None,
                "outer_first_wins": sum(r["outer_first_wins"] for r in group)
                if first["outer_first_wins"] is not None
                else None,
                **{
                    k: sum(r[k] for r in group)
                    for k in (
                        "genuine",
                        "impostor",
                        "true_accepts",
                        "false_accepts",
                        "absent_own_path",
                        "zero_score",
                        "own_majority",
                    )
                },
                **{
                    k: np.mean([r[k] for r in group])
                    for k in ("rank1", "tar", "far", "own_fraction")
                },
            }
        )
    output.mkdir(parents=True)
    _write(output / "summary.csv", totals)
    _write(output / "folds.csv", panels)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--output", type=Path, default=ROOT / "bridge")
    run(**vars(p.parse_args()))
