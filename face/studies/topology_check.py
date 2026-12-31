"""Post-hoc Covered comparison on one original E1 rewire per panel."""

import argparse
from pathlib import Path

import numpy as np

from .connectivity import edges, matched, rewire
from .connectivity_eval import PANEL_SEED, _write, load
from .connectivity_rates import PANELS, RateCheck
from .path_audit import ranked, unit

GRAPHS = ("original", "rewired", "balanced")
PATHS = ("h3", "h3_sym", "h4_unit", "inductive_h4")
CONTROLS = ("cosine", "link_cosine", "weighted_centroid")
METHODS = CONTROLS + tuple(f"{g}_{k}" for g in GRAPHS for k in PATHS)


def balance(graph, target, max_steps=5000):
    """Find diag(x) graph diag(x) with the requested positive row sums or fail."""
    if (
        graph.shape != (len(target), len(target))
        or not np.array_equal(graph, graph.T)
        or np.any(graph < 0)
        or not np.isfinite(graph).all()
        or np.any(graph.sum(1) <= 0)
        or not np.all(np.isfinite(target) & (target > 0))
    ):
        raise ValueError("Expected a symmetric nonnegative graph with positive strengths")
    x = np.ones(len(graph))
    for step in range(max_steps + 1):
        actual = x * (graph @ x)
        error = np.max(np.abs(actual / target - 1))
        if error < 1e-10:
            scaled = graph * np.outer(x, x)
            residual = np.max(np.abs(scaled.sum(1) / target - 1))
            if residual < 1e-8 and np.array_equal(graph > 0, scaled > 0):
                return scaled, step, float(residual)
            raise RuntimeError("Scaling changed support or missed tolerance")
        if not np.isfinite(error) or (actual <= 0).any() or step == max_steps:
            break
        x *= np.sqrt(target / actual)
    raise RuntimeError(f"Strength scaling failed after {step} steps, relative error {error}")


def paths(w, graph, strength):
    """Use exact original denominators when testing the strength-matched graph."""
    d = w.sum(1)
    full = strength + w.sum(0)
    a = w / d[:, None]
    flat = a / full
    middle = flat @ graph
    h3_flat = middle @ flat.T
    step = middle / np.sqrt(full)
    inductive = ((a / strength) @ graph) / np.sqrt(strength)
    return {
        "h3": h3_flat * d,
        "h3_sym": h3_flat * np.sqrt(np.outer(d, d)),
        "h4_unit": unit(step @ step.T),
        "inductive_h4": unit(inductive @ inductive.T),
    }


def compare(q, r, seed):
    w, graph, _ = edges(q, r)
    raw, stats = rewire(graph, seed)
    strength = graph.sum(1)
    scaled, steps, residual = balance(raw, strength)
    if not np.array_equal((graph > 0).sum(1), (scaled > 0).sum(1)):
        raise RuntimeError("Reference degree changed")
    mask = np.triu(raw > 0, 1)
    stats.update(
        seed=seed,
        retained=int((graph[mask] > 0).sum()),
        iterations=steps,
        max_relative_error=residual,
        changed_tenfold=int((np.abs(np.log10(scaled[mask] / raw[mask])) >= 1).sum()),
    )
    centroid = w @ r
    scores = {
        "cosine": q @ q.T,
        "link_cosine": unit(w @ w.T),
        "weighted_centroid": unit(centroid @ centroid.T),
    }
    for name, g in zip(GRAPHS, (graph, raw, scaled), strict=True):
        denom = g.sum(1) if name == "rewired" else strength
        scores.update({f"{name}_{k}": m for k, m in paths(w, g, denom).items()})
    return scores, stats


def run(root, output):
    if output.exists():
        raise FileExistsError(output)
    _, (views, _) = load(root)
    panels = np.random.default_rng(PANEL_SEED).permutation(2000).reshape(PANELS, 80)
    labels = np.repeat(np.arange(80), 12)
    checks = RateCheck(methods=METHODS)
    records = []
    for i, people in enumerate(panels):
        q = views[people, :12].reshape(-1, 512).astype(np.float64)
        r = views[people, 12:].reshape(-1, 512).astype(np.float64)
        print(f"Covered panel {i + 1}/{PANELS}", flush=True)
        scores, stats = compare(q, r, 10000 + 2 * i)
        checks.add(i, scores, labels)
        triples = matched(scores["cosine"], labels)["nearest"]
        for key in METHODS:
            records.append(
                {
                    "panel": i + 1,
                    "method": key,
                    "triples": triples.shape[1],
                    "accuracy": ranked(scores[key], triples),
                    **stats,
                }
            )
        del scores
    rates = checks.results()
    for row in records:
        row.update({key: "" for key in rates[0] if key != "method"})
    for rate in rates:
        rows = [row for row in records if row["method"] == rate["method"]]
        summary = dict.fromkeys(records[0], "")
        summary.update(
            panel="all",
            triples=sum(row["triples"] for row in rows),
            accuracy=np.mean([row["accuracy"] for row in rows]),
            **rate,
        )
        records.append(summary)
    _write(output, records)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path("runs/face-connectivity-v1"))
    parser.add_argument("--output", type=Path, default=Path("face/reviews/topology.csv"))
    run(**vars(parser.parse_args()))
