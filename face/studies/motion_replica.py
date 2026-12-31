"""Replay the hidden-order diagnostic on the second MS1MV2 panel without retuning."""

import argparse
from pathlib import Path

from ..artifacts import write_json
from .connectivity_eval import _write
from .motion_bootstrap import intervals
from .motion_data import REPLICA
from .motion_order import order_scores, paired, summarize
from .motion_study import cutoff, identification, verification
from .motion_templates import coverage, cross, extremes, load
from .score import require


def variants(t):
    base = cross(t.center)
    d = cross(t.direction)
    return {
        "mean": base,
        "signed_010": base + 0.1 * d,
        "order_free_010": base + 0.1 * abs(d),
        "reversed_010": base - 0.1 * d,
        "signed_only": d,
        "all_eight": cross(t.pooled),
    }


def verify(name, cal, test, tables):
    c, t = variants(cal), variants(test)
    for key, s in t.items():
        tag = {"model": name, "method": key}
        tables["identification"].append({**tag, **identification(s, t["mean"])})
        for far in [0.001, 0.0001]:
            cfg = {**tag, "target": far}
            for rule, data in [("calibrated", c), ("roc", t)]:
                result = verification(
                    s, t["mean"], cutoff(data[key], far), cutoff(data["mean"], far)
                )
                tables["verification"].append({**cfg, "rule": rule, **result})
            if key in ("signed_010", "order_free_010"):
                tables["uncertainty"].append(
                    {**cfg, **intervals(c["mean"], c[key], t["mean"], s, far=far)}
                )


def run(output):
    if output.exists():
        raise FileExistsError(output)
    original, g, x = load()
    meta, h, y = load(REPLICA, replica=True)
    require(
        original["reserve_range"][1] == meta["permutation_range"][0]
        and original["ordered_rgb_sha256"] == meta["first_ordered_rgb_sha256"]
        and meta["cross_panel_exact_rgb_overlap"] == 0,
        "Unexpected or overlapping draw",
    )
    keep, idx = extremes(h)
    tables = {
        k: [] for k in ("order", "comparisons", "verification", "identification", "uncertainty")
    }
    for name in x:
        scores, w, cal, test = order_scores(x[name], g, (y[name], h))
        require(w == {"mbf": 4.0, "a0": 0.25}[name], "Changed calibration")
        tables["order"].extend(summarize(name, scores, w, test))
        for other in ("shared", "shared_2000_degree1", "shared_2000_degree2"):
            tables["comparisons"].append(
                {"model": name, "control": other, **paired(scores["own"], scores[other])}
            )
        verify(name, cal, test, tables)
        print(name, "completed", flush=True)
    output.mkdir(parents=True)
    write_json(output / "panel.json", {"source": meta, "support": coverage(h, idx, keep)})
    for key, rows in tables.items():
        _write(output / (key + ".csv"), rows)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--output", type=Path, default=Path("runs/face-motion-v1/replica_scores"))
    run(**vars(p.parse_args()))
