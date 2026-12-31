"""Post-hoc E1/E2 control using symmetric endpoint-wise score normalization."""

import argparse
from collections import defaultdict
from pathlib import Path

import numpy as np

from .connectivity import K, _affinity, _centroid_cosine, evaluate, matched
from .connectivity_eval import GALLERIES, PANEL_SEED, SETS, _write, load
from .connectivity_rates import PANELS, RateCheck

METHODS = ("cosine", "s_norm", "as_norm", "weighted_centroid")


def symmetric(direct, cohort, k=None):
    """Average the two endpoint z-scores using population standard deviations."""
    if cohort.ndim != 2 or direct.shape != (len(cohort), len(cohort)):
        raise ValueError("Expected one cohort row per endpoint")
    if k is not None:
        if not 2 <= k <= cohort.shape[1]:
            raise ValueError("Invalid cohort size")
        cohort = np.partition(cohort, -k, axis=1)[:, -k:]
    sigma = cohort.std(axis=1, keepdims=True)
    if not np.all(np.isfinite(sigma) & (sigma > 0)):
        raise ValueError("Undefined cohort standard deviation")
    z = (direct - cohort.mean(axis=1, keepdims=True)) / sigma
    return (z + z.T) / 2


def scores(direct, query, reference):
    cohort = query @ reference.T
    links, _ = _affinity(cohort, K)
    return {
        "cosine": direct,
        "s_norm": symmetric(direct, cohort),
        "as_norm": symmetric(direct, cohort, K),
        "weighted_centroid": _centroid_cosine(links, reference),
    }


def run(root, output):
    if output.exists():
        raise FileExistsError(output)
    _, (views, external) = load(root)
    rng = np.random.default_rng(PANEL_SEED)
    endpoints, donors = [rng.permutation(2000).reshape(PANELS, 80) for _ in range(2)]
    labels = np.repeat(np.arange(80), 12)
    rates = {name: RateCheck(METHODS) for name in GALLERIES}
    records = defaultdict(list)
    for panel, (ids, other) in enumerate(zip(endpoints, donors, strict=True)):
        q = views[ids, :12].reshape(-1, 512).astype(np.float64)
        direct = q @ q.T
        subsets = matched(direct, labels)
        for gallery, check in rates.items():
            r = views[ids, 12:] if gallery == "covered" else external[other]
            matrices = scores(direct, q, r.reshape(-1, 512).astype(np.float64))
            check.add(panel, matrices, labels)
            for subset in SETS:
                _, ranking = evaluate(matrices, subsets[subset])
                for row in ranking:
                    records[gallery, row["method"], subset].append(row)
    rows = []
    for gallery, check in rates.items():
        for rate in check.results():
            groups = {s: records[gallery, rate["method"], s] for s in SETS}
            counts = {
                "nearest_" + key: sum(r[key] for r in groups["nearest"])
                for key in ("triples", "wins", "ties", "corrected", "lost")
            }
            accuracy = {
                s: float(np.mean([r["accuracy"] for r in group])) for s, group in groups.items()
            }
            rows.append({"gallery": gallery, **rate, **counts, **accuracy})
    output.parent.mkdir(parents=True, exist_ok=True)
    _write(output, rows)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path("runs/face-connectivity-v1"))
    parser.add_argument("--output", type=Path, default=Path("runs/face-connectivity-v1/cohort.csv"))
    run(**vars(parser.parse_args()))
