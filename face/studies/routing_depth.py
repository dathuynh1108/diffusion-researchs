"""Post-hoc comparison of two vs three hops with the same scaling and routing."""

import argparse
from pathlib import Path

import numpy as np

from .connectivity import K, edges
from .connectivity_eval import PANEL_SEED, _write, load
from .connectivity_rates import CALIBRATION, PANELS
from .path_audit import StratifiedRates, basis, unit
from .routing_replication import aggregate, measure, read_data
from .score import require

METHODS = ("cosine", "centroid", "h2_sym", "h3_sym", "h2_static", "h3_static")


def scores(query, reference, k=K):
    w, g, _ = edges(query, reference, k)
    d = w.sum(1)
    z = w @ reference
    result = {"cosine": query @ query.T, "centroid": unit(z @ z.T)}
    scale = np.sqrt(np.outer(d, d))
    for name, include in (("sym", True), ("static", False)):
        x, s = basis(w, g, include)
        result["h2_" + name] = (x @ x.T) * scale
        result["h3_" + name] = ((x @ s) @ x.T) * scale
    return result, {}


def run(root, cache, cutoffs, output):
    if output.exists():
        raise FileExistsError(output)
    views, original = read_data(cache, cutoffs)
    _, (calibration, _) = load(root)
    panels = np.random.default_rng(PANEL_SEED).permutation(2000).reshape(PANELS, 80)
    checks = StratifiedRates(METHODS)
    labels = np.repeat(np.arange(80), 12)
    for i, people in enumerate(panels[:CALIBRATION]):
        q = calibration[people, :12].reshape(-1, 512).astype(np.float64)
        r = calibration[people, 12:].reshape(-1, 512).astype(np.float64)
        checks.add(i, scores(q, r)[0], labels)
    thresholds = checks.thresholds()
    for name in ("cosine", "centroid", "h3_sym"):
        require(abs(original[name] - thresholds[name]) < 1e-12, "Changed calibration")
        thresholds[name] = original[name]
    rows = measure(views, thresholds, methods=METHODS, scorer=scores)
    summary = [{**row, "threshold": thresholds[row["method"]]} for row in aggregate(rows, METHODS)]
    output.mkdir(parents=True)
    _write(output / "panels.csv", rows)
    _write(output / "rates.csv", summary)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root", type=Path, default=Path("runs/face-connectivity-v1"))
    p.add_argument("--cache", type=Path, default=Path("runs/face-review-v1/routing_data"))
    p.add_argument(
        "--cutoffs", type=Path, default=Path("face/reviews/intervention/paths/rates.csv")
    )
    p.add_argument("--output", type=Path, default=Path("runs/face-review-v1/routing_depth"))
    run(**vars(p.parse_args()))
