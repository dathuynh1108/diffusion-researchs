"""Post-hoc negative control and threshold strata for the frozen E1/E2 screen."""

import argparse
from collections import defaultdict
from pathlib import Path

import numpy as np

from .connectivity import _centroid_cosine, edges, kernels, matched
from .connectivity_eval import PANEL_SEED, _write, load
from .connectivity_rates import CALIBRATION, PANELS, _calibrate, _tail


def scores(query, reference):
    links, graph, density = edges(query, reference)
    qr, rr, rq = kernels(links, graph)
    direct = query @ query.T
    return {
        "cosine": direct,
        "low_density": np.broadcast_to(-density, direct.shape),
        "low_degree": np.broadcast_to(-links.sum(1), direct.shape),
        "h2": qr @ rq,
        "h3": (qr @ rr) @ rq,
        "weighted_centroid": _centroid_cosine(links, reference),
    }


def near_boundary(direct, labels, nearest, threshold, width=0.02):
    """Use the direct calibration cutoff only. The two near-tie slices overlap."""
    inside = np.abs(direct - threshold) < width
    accepted = direct >= threshold
    a, p, n = nearest
    window = inside[a, p] & inside[a, n]
    opposite = accepted[a, p] != accepted[a, n]
    yield "window", nearest[:, window]
    yield "straddle", nearest[:, window & opposite]
    # A separate challenge expands beyond the 0.005 near-tie tolerance.
    # Keep the closest opposite-side negative for each eligible ordered positive.
    rows = []
    for i in range(len(direct)):
        genuine = labels == labels[i]
        for j in np.flatnonzero(inside[i] & genuine):
            if i == j:
                continue
            eligible = inside[i] & ~genuine & (accepted[i] != accepted[i, j])
            others = np.flatnonzero(eligible)
            if len(others):
                k = others[np.argmin(np.abs(direct[i, j] - direct[i, others]))]
                rows.append((i, j, k))
    yield "wide_straddle", np.asarray(rows, dtype=int).reshape(-1, 3).T


def audit(matrices, triples):
    """Pair each comparison with the candidate-only low-density decision."""
    a, p, n = triples
    gaps = {key: matrix[a, p] - matrix[a, n] for key, matrix in matrices.items()}
    for method, gap in gaps.items():
        if not np.isfinite(gap).all():
            raise ValueError("Non-finite score gap")
        yield (
            method,
            {
                "triples": len(a),
                "anchors": len(np.unique(a)),
                "positives": len(np.unique(a * len(matrices["cosine"]) + p)),
                "wins": int((gap > 0).sum()),
                "ties": int((gap == 0).sum()),
                "fixes_density": int(((gap > 0) & (gaps["low_density"] < 0)).sum()),
                "loses_density": int(((gap < 0) & (gaps["low_density"] > 0)).sum()),
            },
        )


def summarize(groups):
    for (gallery, subset, method), panels in groups.items():
        counts = {k: sum(r[k] for r in panels) for k in panels[0]}
        eligible = [r for r in panels if r["triples"]]
        yield {
            "gallery": gallery,
            "subset": subset,
            "method": method,
            "panels": len(panels),
            "nonempty": len(eligible),
            **counts,
            "panel_mean": (
                float(np.mean([(r["wins"] + r["ties"] / 2) / r["triples"] for r in eligible]))
                if eligible
                else None
            ),
            "pooled": (
                (counts["wins"] + counts["ties"] / 2) / counts["triples"] if eligible else None
            ),
        }


def run(root, output):
    if output.exists():
        raise FileExistsError(output)
    _, (views, external) = load(root)
    rng = np.random.default_rng(PANEL_SEED)
    endpoints, donors = [rng.permutation(2000).reshape(PANELS, 80) for _ in range(2)]
    labels = np.repeat(np.arange(80), 12)
    negatives = labels[:, None] != labels[None, :]
    total = CALIBRATION * int(negatives.sum())
    tails = []
    groups = defaultdict(list)
    for panel, (ids, other) in enumerate(zip(endpoints, donors, strict=True)):
        q = views[ids, :12].reshape(-1, 512).astype(np.float64)
        direct = q @ q.T
        sets = matched(direct, labels)
        nearest = sets["nearest"]
        if panel < CALIBRATION:
            tails.append(_tail(direct[negatives], total // 1000))
        else:
            if panel == CALIBRATION:
                threshold = _calibrate(tails, total)["threshold"]
                print(f"Frozen cosine threshold {threshold:.17g}", flush=True)
            sets["test_nearest"] = nearest
            sets.update(near_boundary(direct, labels, nearest, threshold))
        for name, ref in (("covered", views[ids, 12:]), ("external", external[other])):
            matrices = scores(q, ref.reshape(-1, 512).astype(np.float64))
            _, p, n = nearest
            low = matrices["low_density"][0]
            close = np.abs(low[p] - low[n]) < 0.01
            for subset, triples in {
                **sets,
                "density_matched": nearest[:, close],
            }.items():
                for method, record in audit(matrices, triples):
                    groups[name, subset, method].append(record)
    output.parent.mkdir(parents=True, exist_ok=True)
    _write(output, list(summarize(groups)))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path("runs/face-connectivity-v1"))
    parser.add_argument(
        "--output", type=Path, default=Path("runs/face-connectivity-v1/density.csv")
    )
    run(**vars(parser.parse_args()))


if __name__ == "__main__":
    main()
