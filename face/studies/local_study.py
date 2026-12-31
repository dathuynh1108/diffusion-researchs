"""One unseen image against a fixed two-slot gallery. Export only panel summaries."""

import argparse
from pathlib import Path

import numpy as np
import torch

from ..artifacts import write_json
from . import local_model as model
from . import local_panel, motion_templates
from .connectivity_eval import _write
from .local_intervals import compare
from .motion_data import REPLICA
from .motion_study import verification
from .score import require

FARS = (0.0001, 0.001)
PROBES = ("turned", "first", "front")


def boundaries(scores):
    n = len(scores)
    require(
        n > 1 and scores.shape == (n, n) and np.isfinite(scores).all(),
        "Expected finite square scores",
    )
    values = -scores
    np.fill_diagonal(values, np.inf)
    flat = values.reshape(-1)
    ranks = [int(n * (n - 1) * f) for f in FARS]
    flat.partition(ranks)
    return {f: -float(flat[r]) for f, r in zip(FARS, ranks, strict=True)}


def masks(panel):
    _, g = panel.pair()
    low, high = g[:, 0, 1], g[:, 1, 1]
    inside = (panel.pose >= low) & (panel.pose <= high)
    return {
        "inside": inside,
        "outside": ~inside,
        "small": abs(panel.pose) < 0.3,
        "large": abs(panel.pose) >= 0.3,
    }


def rank(scores, base):
    correct = scores.argmax(1) == np.arange(len(scores))
    before = base.argmax(1) == np.arange(len(scores))
    return {
        "n": len(scores),
        "correct": int(correct.sum()),
        "gain": int((correct & ~before).sum()),
        "loss": int((~correct & before).sum()),
        "cosine": scores.trace() / len(scores),
    }


def strata(score, ref, cut, base_cut, panel):
    accepted = score.diagonal() > cut
    before = ref.diagonal() > base_cut
    for key, mask in masks(panel).items():
        yield {
            "subset": key,
            "labels": int(mask.sum()),
            "baseline_ta": int(before[mask].sum()),
            "ta": int(accepted[mask].sum()),
            "fix": int((mask & accepted & ~before).sum()),
            "break": int((mask & before & ~accepted).sum()),
        }


def evaluate(panels, prior, device, model_name, probe, tables):
    _, test = panels
    run = {"model": model_name, "probe": probe}
    refs = {}
    audits = [{}, {}]

    def stream(p, audit):
        yield from model.static_scores(p, device)
        if probe == "turned":
            yield from model.responses(p, prior, audit, device)

    streams = [stream(p, a) for p, a in zip(panels, audits, strict=True)]
    for (a, c), (key, s) in zip(*streams, strict=True):
        require(a == key, "Calibration mismatch")
        cuts = {"cal": boundaries(c), "roc": boundaries(s)}
        if key in ("random", "span"):
            refs[key] = (c, s, cuts)
        control = (
            "random"
            if key in ("random", "span", "frontal", "confidence", "extent", "eight")
            else "span"
        )
        bc, bs, base_cuts = refs[control]
        tag = {**run, "method": key, "baseline": control}
        tables["ranking"].append({**tag, **rank(s, bs)})
        for rule in cuts:
            for far in FARS:
                extra = {**tag, "rule": rule, "target": far}
                cut, base_cut = cuts[rule][far], base_cuts[rule][far]
                stats = verification(s, bs, cut, base_cut)
                tables["verification"].append({**extra, **stats})
                if rule == "roc" and far == FARS[0]:
                    tables["slices"].extend(
                        {**extra, **r} for r in strata(s, bs, cut, base_cut, test)
                    )
                    if key in ("random", "span", "personal", "eight"):
                        print(model_name, probe, key, stats["ta"], stats["fa"], flush=True)
        if key == "span" or (probe == "turned" and key in ("personal", "local")):
            tables["intervals"].append(
                {**tag, "target": FARS[0], **compare(bc, c, bs, s, far=FARS[0])}
            )
    if probe == "turned":
        for name, values in zip(("cal", "test"), audits, strict=True):
            tables["audit"].append({"model": model_name, "split": name, **values})


def describe(g):
    keep = model.eligible(g)
    ok = g[keep]
    ix = model.enroll(ok[:, 0])["span"]
    i = np.arange(len(ok))
    lo, hi = ok[i[:, None], 0, ix, 1].T
    probes = {}
    for key in PROBES:
        p = ok[i, 1, model.query(ok[:, 1], key), 1]
        probes[key] = {
            "median_absolute_offset": float(np.median(abs(p))),
            "bracketed": int(((lo <= p) & (p <= hi)).sum()),
            "large": int((abs(p) >= 0.3).sum()),
        }
    return {
        "total": len(g),
        "kept": len(ok),
        "bracket_zero": int(((lo < 0) & (hi > 0)).sum()),
        "median_range": float(np.median(hi - lo)),
        "probes": probes,
    }


def run(output, device):
    if output.exists():
        raise FileExistsError(output)
    first, g, x = motion_templates.load()
    second, h, y = motion_templates.load(REPLICA, replica=True)
    final, j, z = local_panel.load()
    require(
        first["reserve_range"][1] == second["permutation_range"][0]
        and second["reserve_range"][1] == final["permutation_range"][0],
        "Overlapping draws",
    )
    require(
        [first["ordered_rgb_sha256"], second["ordered_rgb_sha256"]]
        == list(final["prior_ordered_rgb_sha256"]),
        "Previous panels changed",
    )
    support = {name: describe(v) for name, v in zip(("fit", "cal", "test"), (g, h, j), strict=True)}
    tables = {k: [] for k in ("verification", "ranking", "intervals", "slices", "audit")}
    for key in ("mbf", "a0"):
        prior = model.shared_response(model.prepare(x[key], g))
        for probe in PROBES:
            panels = (model.prepare(y[key], h, probe), model.prepare(z[key], j, probe))
            evaluate(panels, prior, device, key, probe, tables)
    output.mkdir(parents=True)
    write_json(
        output / "metadata.json",
        {
            "holdout": final,
            "support": support,
            "device": device,
            "torch": str(torch.__version__),
            "numpy": np.__version__,
        },
    )
    for k, rows in tables.items():
        _write(output / (k + ".csv"), rows)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--device", choices=["cpu", "cuda"], default="cpu")
    p.add_argument("--output", type=Path, default=Path("runs/face-local-v1/results"))
    run(**vars(p.parse_args()))
