"""Exploratory reverse transfer and controls removing shared reference evidence."""

import argparse
import json
from pathlib import Path

import numpy as np
from scipy.special import expit

from . import cluster_ci, equal_tar, lfw_panel
from .benchmark import cutoff, write
from .cfp import load
from .state_model import affinity, features, fit, gate, predict, squared_distance
from .state_transfer import PRIMARY, check_inventory, metrics, rotations
from .state_trial import data, masks

KEEP = (
    "cosine",
    "cross",
    "only_f",
    "binary_bounded",
    "degree_bounded",
    "overlap_bounded",
    "center_bounded",
    "hard",
    "unconditional",
    "direct_bounded",
    "shuffled_bounded",
    PRIMARY,
)
CONTROL = (
    "cross",
    "cosine",
    "only_f",
    "binary_bounded",
    "degree_bounded",
    "overlap_bounded",
    "hard",
    "hard_half",
    "unconditional",
    "separate",
    "top_match",
)


def extra(x, refs, model, cross):
    """No shared photo, exact top match, or binarize the fitted confidence."""
    f = features(x, refs, model["gate"])
    a, t = model["presence"]
    p, q = expit(a + t * f["second"])
    p, q = p[:, None, :, None], q[None, :, None, :]
    agree = affinity(*f["top"]) > 1 - 1.0e-10
    outside = np.sqrt((1 - p) * (1 - q))
    inside = np.sqrt(p * q)
    result = {
        k: cross - squared_distance(outside, inside, h).reshape(cross.shape)
        for k, h in [("separate", 0.0), ("top_match", agree)]
    }
    left, right = p > 0.5, q > 0.5
    h = affinity(*f["diffuse"]).clip(0, 1)
    penalty = squared_distance(~left & ~right, left & right, h)
    result["hard_half"] = cross - penalty.reshape(cross.shape)
    return result


def panels(draws, model, condition):
    choices = masks(len(draws[0][1]))
    keys = ("half", "other") if condition == "pooled" else (condition,)
    flags = []
    blocks = []
    for k in keys:
        mask = choices[k]
        for x, r, donor in draws:
            refs = np.where(mask[:, None, None], r, donor).reshape(-1, x.shape[-1])
            scores = predict(x, refs, model)
            out = {name: scores[name] for name in KEEP}
            out.update(extra(x, refs, model, out["cross"]))
            blocks.append(out)
            flags.extend([mask] * len(out["cross"]))
    return {k: np.concatenate([b[k] for b in blocks]) for k in blocks[0]}, np.stack(
        flags
    )


def calibrate(draws, model):
    limits = {}
    for key in masks(len(draws[0][1])):
        scores, _ = panels(draws, model, key)
        for k, z in scores.items():
            limits[k] = max(limits.get(k, -np.inf), cutoff(z, 1000))
    return {"1000": limits}


def reverse_head(z, donor):
    x, r, b = next(rotations(z[:237], donor[:237]))
    model = fit(x, r, b)
    draws = list(rotations(z[237:474], donor[237:474]))
    x = np.concatenate([v[0] for v in draws], axis=1)
    model["gate"] = gate(x, draws[0][2].reshape(-1, z.shape[-1]))
    model["thresholds"] = calibrate(draws, model)
    return model


def measure(meta, s, covered, model, controls):
    rows = [{**meta, **r} for r in metrics(s, covered, model)]
    cuts = model["thresholds"]["1000"]
    ci = []
    equal = []
    for name in controls:
        a, b = s[PRIMARY], s[name]
        details = dict(**meta, method=PRIMARY, reference=name)
        ci.append(
            {
                **details,
                **cluster_ci.compare(
                    a, b, cuts[PRIMARY], cuts[name], 1000, covered=covered
                ),
            }
        )
        equal.append(
            {
                **details,
                **equal_tar.compare(a, b, s["cross"], cuts["cross"], covered=covered),
            }
        )
    return rows, ci, equal


def run(cfp, lfw, heads, output):
    check_inventory(lfw)
    cfp = load(cfp)
    source = json.loads(heads.read_text())
    tables = ([], [], [])
    reverse_models = {}
    for enc, (z, b) in lfw_panel.load(lfw).items():
        features_cfp = cfp[enc].z
        if len(z) != 610:
            raise ValueError("Unexpected LFW panel")
        model = reverse_head(z, b)
        reverse_models[enc] = model
        endpoint, donor = np.split(features_cfp, 2)
        x, own, aux = data(endpoint, donor)
        for shots, r, d in [(2, own, aux), (6, endpoint[:, 4:10], donor[:, 4:10])]:
            for coverage in ["pooled", "full", "external"]:
                s, covered = panels([(x, r, d)], model, coverage)
                meta = {
                    "encoder": enc,
                    "test": "CFP",
                    "coverage": coverage,
                    "shots": shots,
                }
                controls = CONTROL if coverage != "external" else ("cross",)
                for table, rows in zip(
                    tables, measure(meta, s, covered, model, controls), strict=True
                ):
                    table.extend(rows)
                del s
        print(enc, "reverse", flush=True)
        forward = source[enc]
        check = calibrate([data(features_cfp[236:355], features_cfp[355:])], forward)
        for name in KEEP:
            if not np.isclose(
                check["1000"][name],
                forward["thresholds"]["1000"][name],
                atol=1.0e-10,
                rtol=0,
            ):
                raise ValueError("Drift in frozen calibration")
            check["1000"][name] = forward["thresholds"]["1000"][name]
        forward["thresholds"] = check
        s, covered = panels(list(rotations(z, b)), forward, "pooled")
        meta = {"encoder": enc, "test": "LFW", "coverage": "pooled", "shots": 2}
        for table, rows in zip(
            tables,
            measure(meta, s, covered, forward, ("separate", "top_match", "hard_half")),
            strict=True,
        ):
            table.extend(rows)
        del s
        print(enc, "ablation", flush=True)
    for tag, rows in zip(
        ("reverse", "reverse_ci", "reverse_equal"), tables, strict=True
    ):
        write(output / f"{tag}.csv", rows)
    with (output / "reverse_heads.json").open("x") as f:
        json.dump(reverse_models, f, sort_keys=True, allow_nan=False, indent=2)
        f.write("\n")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for key in ("cfp", "lfw", "heads", "output"):
        p.add_argument(key, type=Path)
    args = p.parse_args()
    run(args.cfp, args.lfw, args.heads, args.output)
