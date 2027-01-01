"""Post-hoc spectral and neighborhood-size controls for the 128-D head."""

import argparse
from pathlib import Path

import numpy as np

from ..reviews.teacher_study.analysis.compact_head import CompactHead
from . import image_report, image_verify, metric_head, metric_report, metric_study


def align_spectrum(graph, reference):
    """Transfer all singular values, ordered, to the reference directions."""
    left, _, right = np.linalg.svd(reference.matrix.astype(float), full_matrices=False)
    values = np.linalg.svd(graph.matrix.astype(float), compute_uv=False)
    return CompactHead((left * values) @ right, reference.offset)


def restricted(x, pca, size=4):
    """All views still contribute. Only the within-owner neighborhood is smaller."""
    x = x.astype(float)
    x /= np.linalg.norm(x, axis=2, keepdims=True)
    n, views, d = x.shape
    if size < 3 or views % size:
        raise ValueError("Expected equal neighborhoods of at least three views")
    order = np.random.default_rng(881).permuted(
        np.broadcast_to(np.arange(views), (n, views)), axis=1
    )
    groups = x[np.arange(n)[:, None], order].reshape(-1, size, d)
    p = next(v for k, v in metric_head.teacher.walk_blocks(groups) if k == "one")
    # Center on each whole identity, preserving its 32 samples in the scatter.
    local = (p @ groups).reshape(n, views, d)
    w = metric_head._unit_trace(metric_head._within(x))
    g = metric_head._unit_trace(metric_head._within(local))
    return metric_head._head(pca.matrix.astype(float), (2 * w + g) / 3, pca.offset)


def run(original, frozen, work, results, out):
    rows = []
    for panel in ("fresh", "main"):
        measurements = {}
        for seed in image_report.SEEDS:
            folder = f"seed-{seed}"
            src, _ = metric_study._source(panel, seed, frozen, original, work)
            val, test = metric_study._load(src, metric_study.LAYOUT[panel])
            store = results / panel / "heads" / folder
            graph = CompactHead.load(store / "graph.npz")
            wccn = CompactHead.load(store / "wccn.npz")
            models = {
                "graph": graph,
                "aligned": align_spectrum(graph, wccn),
                "four": restricted(
                    np.load(original / "fit" / (folder + ".npy"), allow_pickle=False),
                    CompactHead.load(store / "pca.npz"),
                ),
            }
            for key, head in models.items():
                scores = image_verify.summarize(head.encode(val), head.encode(test))
                measurements.setdefault(key, {})[seed] = scores
            print(panel, seed, flush=True)
        _, differences = metric_report.summarize(
            measurements, [("graph", "aligned"), ("graph", "four")], []
        )
        rows.extend({"panel": panel, **item} for item in differences)
    metric_study._save(out, rows)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("original", "frozen", "work", "results", "out"):
        parser.add_argument("--" + key, type=Path, required=True)
    run(**vars(parser.parse_args()))
