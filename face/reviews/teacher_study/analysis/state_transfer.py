"""Evaluate frozen heads on repeated, equal-owner LFW trials, with no fitting."""

import argparse
import json
from itertools import combinations
from pathlib import Path

import numpy as np

from . import cluster_ci, equal_tar
from .benchmark import cutoff, rates, write
from .lfw_panel import load
from .state_trial import masks, score

PRIMARY = "diffuse_bounded"
CONTROLS = (
    "cross",
    "cosine",
    "only_f",
    "binary_bounded",
    "center_bounded",
    "degree_bounded",
    "overlap_bounded",
    "shuffled_bounded",
    "hard",
    "unconditional",
    "direct_bounded",
    "link_bounded",
)
SETTINGS = (("half", 2), ("full", 2), ("external", 0), ("half", 1), ("full", 1))


def rotations(z, donor):
    if z.shape[1] != 4 or donor.shape != (len(z), 2, z.shape[-1]):
        raise ValueError("Expected four endpoint slots and two donor slots")
    for i, j in combinations(range(4), 2):
        x = z[:, [i, j]].swapaxes(0, 1)[:, None]
        r = np.delete(z, [i, j], axis=1)
        yield x, r, donor


def matrices(z, donor, model, coverage, shots):
    n = len(z)
    m = masks(n)
    selected = (m["half"], m["other"]) if coverage == "half" else (m[coverage],)
    shape = (6 * len(selected), n, n)
    coverage_rows = np.repeat(selected, 6, axis=0)
    arrays = {k: np.empty(shape) for k in model["thresholds"]["1000"]}
    for group, mask in enumerate(selected):
        for slot, panel in enumerate(rotations(z, donor)):
            scores = score(panel, model, mask, shots=shots or 2)
            if scores.keys() != arrays.keys():
                raise ValueError("Frozen thresholds and scorer disagree")
            for name, value in scores.items():
                arrays[name][6 * group + slot] = value[0]
    return arrays, coverage_rows


def positive_cut(z, count):
    """Highest inclusive threshold meeting the genuine count, keeping all ties."""
    if count == 0:
        return np.inf
    pos = z.diagonal(axis1=-2, axis2=-1).ravel()
    return float(np.partition(pos, -count)[-count])


def split_counts(accepted, covered):
    hit = accepted.diagonal(axis1=-2, axis2=-1)
    summary = {"tp_in": int(hit[covered].sum()), "tp_out": int(hit[~covered].sum())}
    count = np.zeros(3, dtype=int)
    for flags, a in zip(covered, accepted, strict=True):
        i, j = np.nonzero(a)
        keep = i != j
        total = flags[i[keep]].astype(int) + flags[j[keep]]
        count += np.bincount(total, minlength=3)
    return {**summary, **{f"fa{i}": int(v) for i, v in enumerate(count)}}


def metrics(arrays, covered, model):
    cross = arrays["cross"]
    diag = cross.diagonal(axis1=-2, axis2=-1)
    for d, cuts in model["thresholds"].items():
        n = int((diag > cuts["cross"]).sum())
        roc = {k: cutoff(z, int(d)) for k, z in arrays.items()}
        match = {k: positive_cut(z, n) for k, z in arrays.items()}
        for rule, limits in [("fixed", cuts), ("roc", roc), ("equal_tar", match)]:
            accept = np.greater_equal if rule == "equal_tar" else np.greater
            ref = accept(diag, limits["cross"])
            for method, z in arrays.items():
                a = accept(z, limits[method])
                pos = a.diagonal(axis1=-2, axis2=-1)
                yield dict(
                    method=method,
                    denom=int(d),
                    rule=rule,
                    threshold=limits[method],
                    **rates(a, ref),
                    **split_counts(a, covered),
                    owners_fixed=int((pos & ~ref).any(0).sum()),
                    owners_lost=int((~pos & ref).any(0).sum()),
                )


def intervals(arrays, covered, model, details):
    for d, cuts in model["thresholds"].items():
        controls = CONTROLS if details and d == "1000" else ("cross",)
        for name in controls:
            a, b = arrays[PRIMARY], arrays[name]
            ci = cluster_ci.compare(
                a, b, cuts[PRIMARY], cuts[name], int(d), covered=covered
            )
            match = equal_tar.compare(
                a, b, arrays["cross"], cuts["cross"], covered=covered
            )
            yield (
                dict(method=PRIMARY, reference=name, **ci),
                dict(method=PRIMARY, reference=name, denom=int(d), **match),
            )


def check_inventory(root):
    """Reject a revised two-slot donor population, even with 610 endpoints."""
    parts = []
    for path in sorted((root / "paired").glob("block-*.npz")):
        with np.load(path, allow_pickle=False) as b:
            parts.append(b["labels"])
    if not parts:
        raise ValueError("No paired inventory")
    counts = np.unique(np.concatenate(parts), return_counts=True)[1]
    if np.bincount(counts).tolist() != [0, 4067, 779, 291, 610]:
        raise ValueError("Expected 4067/779/291/610 people with one to four slots")


def run(root, heads, output):
    check_inventory(root)
    models = json.loads(heads.read_text())
    for enc, (z, donor) in load(root).items():
        if len(z) != 610:
            raise ValueError("Unexpected paired inventory")
        rows, ci, equal = [], [], []
        for coverage, shots in SETTINGS:
            meta = {"encoder": enc, "coverage": coverage, "shots": shots}
            model = models[enc]
            arrays, covered = matrices(z, donor, model, coverage, shots)
            rows.extend({**meta, **row} for row in metrics(arrays, covered, model))
            for first, second in intervals(arrays, covered, model, shots == 2):
                ci.append({**meta, **first})
                equal.append({**meta, **second})
            del arrays
            print(enc, coverage, shots, flush=True)
        for tag, data in (("transfer", rows), ("paired", ci), ("equal", equal)):
            write(output / f"{tag}_{enc}.csv", data)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("lfw", type=Path)
    p.add_argument("heads", type=Path)
    p.add_argument("output", type=Path)
    args = p.parse_args()
    run(args.lfw, args.heads, args.output)
