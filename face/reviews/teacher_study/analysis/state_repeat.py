"""Sensitivity to donor sampling, position order and membership assignment."""

import argparse
import json
from pathlib import Path

import numpy as np
from scipy.special import expit

from .benchmark import write
from .lfw_panel import load
from .state_model import affinity, cross, features, squared_distance
from .state_transfer import check_inventory, rotations, split_counts
from .state_trial import masks


def trial(z, donor, model):
    decisions = {}
    tallies = np.zeros((2, 2), dtype=int)
    cuts = model["thresholds"]["1000"]
    for mask in (masks(len(z))["half"], masks(len(z))["other"]):
        for x, r, b in rotations(z, donor):
            refs = np.where(mask[:, None, None], r, b).reshape(-1, z.shape[-1])
            f = features(x, refs, model["gate"])
            opening = f["second"] > model["gate"]
            for i, group in enumerate((~mask, mask)):
                tallies[i] += np.array(
                    [opening[..., group].size, opening[..., group].sum()]
                )
            intercept, slope = model["cross"]
            s = intercept + slope * cross(f)
            a, t = model["presence"]
            u, v = expit(a + t * f["second"])
            p, q = u[:, None, :, None], v[None, :, None, :]
            outside, inside = np.sqrt((1 - p) * (1 - q)), np.sqrt(p * q)
            scores = {
                "cosine": affinity(*x),
                "cross": s,
                "binary_bounded": s - squared_distance(outside, inside, 1.0),
            }
            for key in ("degree", "diffuse"):
                scores[key + "_bounded"] = s - squared_distance(
                    outside, inside, affinity(*f[key]).clip(0, 1)
                )
            for k, value in scores.items():
                decisions.setdefault(k, []).append(value[0, 0] > cuts[k])
    covered = np.repeat([masks(len(z))[k] for k in ("half", "other")], 6, axis=0)
    ref = np.stack(decisions["cross"]).diagonal(axis1=-2, axis2=-1)
    for name, rows in decisions.items():
        accepted = np.stack(rows)
        hit = accepted.diagonal(axis1=-2, axis2=-1)
        yield {
            "method": name,
            "tp": hit.sum(),
            "fa": accepted.sum() - hit.sum(),
            "lost": (ref & ~hit).sum(),
            "fixed": (hit & ~ref).sum(),
            "owners_missed": (~hit).any(0).sum(),
            **split_counts(accepted, covered),
            "outside": tallies[0, 0],
            "open_out": tallies[0, 1],
            "inside": tallies[1, 0],
            "open_in": tallies[1, 1],
        }


def repeat(lfw, heads):
    check_inventory(lfw)
    models = json.loads(heads.read_text())
    for seed in range(17341, 17351):
        for enc, (z, d) in load(lfw, seed).items():
            for row in trial(z, d, models[enc]):
                yield {"seed": seed, "encoder": enc, **row}
        print(seed, flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for key in ("lfw", "heads", "output"):
        p.add_argument(key, type=Path)
    args = p.parse_args()
    write(args.output / "repeat.csv", list(repeat(args.lfw, args.heads)))
