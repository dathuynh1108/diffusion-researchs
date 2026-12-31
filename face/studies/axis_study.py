"""Replication with an unseen roster and eight separate probes for each person."""

import argparse
from pathlib import Path

import numpy as np
import torch

from ..artifacts import write_json
from . import axis_model as model
from . import local_replication, motion_templates
from .axis_intervals import Tail, compare
from .connectivity_eval import _write
from .motion_data import REPLICA
from .score import require


def compress(g, device, controls):
    n = len(g.center)
    tails, ranks = {}, {}
    for key, scores in model.scores(g, device, controls):
        if key not in tails:
            tails[key] = Tail(n, probes=len(g.queries))
            ranks[key] = []
        tails[key].add(scores)
        ranks[key].append(scores.argmax(1) == np.arange(n))
    return tails, {k: np.stack(v) for k, v in ranks.items()}


def changes(hits, base):
    gained = hits & ~base
    lost = base & ~hits
    net = gained.sum(0) - lost.sum(0)
    return {
        "correct": int(hits.sum()),
        "fix": int(gained.sum()),
        "broken": int(lost.sum()),
        "labels_better": int((net > 0).sum()),
        "labels_worse": int((net < 0).sum()),
    }


def evaluate(keys, c, t, rank, tables):
    for name, tail in t.items():
        info = {**keys, "method": name, "labels": tail.n, "queries": tail.genuine.size}
        tables["rank"].append({**info, **changes(rank[name], rank["mean"])})
        for rule, source in [("roc", t), ("cal", c)]:
            cut = source[name].cut()
            far = tail.far_at(cut)
            mask = tail.genuine > cut
            before = t["mean"].genuine > source["mean"].cut()
            tables["decisions"].append(
                {
                    **info,
                    "rule": rule,
                    "cut": cut,
                    "ta_rate": mask.mean(),
                    "impostors": tail.total,
                    "false_accepts": round(far * tail.total),
                    "far": far,
                    **changes(mask, before),
                }
            )
    for alt, base in [
        ("full", "mean"),
        ("full", "spread"),
        ("spread", "mean"),
        ("direction", "mean"),
        ("full", "donor"),
    ]:
        if not {alt, base} <= t.keys():
            continue
        tag = {**keys, "method": alt, "reference": base}
        matched = t[alt].genuine > t[alt].cut()
        before = t[base].genuine > t[base].cut()
        delta = float(matched.mean() - before.mean())
        print(tag, delta, flush=True)
        tables["paired"].append(
            {
                **tag,
                **changes(matched, before),
                "roc_change": delta,
                **compare(c[base], c[alt], t[base], t[alt]),
            }
        )


def run(output, device):
    if output.exists():
        raise FileExistsError(output)
    torch.set_num_threads(2)
    earlier, geo, z = motion_templates.load()
    fit = model.fit_logit(model.gallery(z["mbf"], geo), device)
    print("Development fit", fit, flush=True)
    require(
        np.allclose(fit["relative"][2:], [0.91068806, -0.10325499], atol=1e-5),
        "Check development coefficients",
    )
    del geo, z
    second, h, y = motion_templates.load(REPLICA, replica=True)
    meta, g, x = local_replication.load()
    require(
        meta["prior_ordered_rgb_sha256"][:2]
        == [earlier["ordered_rgb_sha256"], second["ordered_rgb_sha256"]],
        "Changed earlier draws",
    )
    tables = {k: [] for k in ("rank", "decisions", "paired")}
    for name in ("mbf", "a0"):
        for selection in ("extent", "random"):
            controls = selection == "extent"
            cal, _ = compress(model.gallery(y[name], h, selection), device, controls)
            test, rank = compress(model.gallery(x[name], g, selection), device, controls)
            evaluate({"model": name, "selection": selection}, cal, test, rank, tables)
    output.mkdir(parents=True)
    write_json(
        output / "metadata.json",
        {
            "source": meta,
            "fit": fit,
            "device": device,
            "calibration_labels": len(y["mbf"]),
            "calibration_kept": cal["mean"].n,
            "test_kept": test["mean"].n,
            "seed": 317,
            "draws": 2000,
        },
    )
    for key, rows in tables.items():
        _write(output / (key + ".csv"), rows)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--device", choices=["cpu", "cuda"], default="cpu")
    p.add_argument("--output", type=Path, default=Path("runs/face-local-v1/axis"))
    run(**vars(p.parse_args()))
