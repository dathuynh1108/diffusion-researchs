"""Post-hoc factorization of the frozen DigiFace endpoint scores.

Each member of this diagnostic family uses the same endpoints, neighbors and
temperature. No class information enters the score construction.
"""

import argparse
from pathlib import Path

import numpy as np

from .connectivity import K, edges, matched
from .connectivity_eval import PANEL_SEED, _write, load
from .connectivity_rates import CALIBRATION, PANELS, RateCheck
from .connectivity_swap import crossover, rotate

METHODS = (
    "cosine",
    "centroid",
    "h3",
    "h3_sym",
    "h3_flat",
    "h2_unit",
    "h3_unit",
    "h4_unit",
    "lazy_unit",
    "inductive_lazy",
    "inductive_h4",
    "link_cosine",
)
POOLS = ("covered", "external", "half")


def unit(matrix):
    """Remove both diagonal scales. This alone does not make a matrix PSD."""
    diag = matrix.diagonal()
    if not np.all(diag > 0):
        raise ValueError("Undefined self-normalization")
    scale = np.sqrt(diag)
    return matrix / np.outer(scale, scale)


def basis(links, graph, include_queries):
    """B = A D^-1/2 and S = D^-1/2 G D^-1/2 for A = row-normalized links."""
    degrees = graph.sum(1)
    if include_queries:
        degrees += links.sum(0)
    root = np.sqrt(degrees)
    a = links / links.sum(axis=1, keepdims=True)
    return a / root, graph / np.outer(root, root)


def scores(query, reference, k=K):
    w, g, _ = edges(query, reference, k)
    d = w.sum(1)
    b, s = basis(w, g, True)
    step = b @ s
    m2 = b @ b.T
    m3 = step @ b.T
    m4 = step @ step.T
    inductive, ref_kernel = basis(w, g, False)
    evolved = inductive @ ref_kernel
    centroid = w @ reference
    normalized = unit(m3)
    # An entry above 1 in the unit-diagonal matrix is a two-point PSD violation.
    witness = normalized > 1 + 1e-10
    negative = np.linalg.eigvalsh(normalized)
    stats = {
        "min_eigenvalue": float(negative[0]),
        "negative_eigenvalues": int((negative < -1e-8).sum()),
        "negative_energy": float(np.sum(negative[negative < 0] ** 2) / np.sum(negative**2)),
        "max_entry": float(normalized.max()),
        "above_one": int(np.triu(witness, 1).sum()),
    }
    result = {
        "cosine": query @ query.T,
        "centroid": unit(centroid @ centroid.T),
        "h3": m3 * d[None, :],
        "h3_sym": m3 * np.sqrt(np.outer(d, d)),
        "h3_flat": m3,
        "h2_unit": unit(m2),
        "h3_unit": normalized,
        "h4_unit": unit(m4),
        "lazy_unit": unit(m2 + m3),
        "inductive_lazy": unit((inductive + evolved) @ inductive.T),
        "inductive_h4": unit(evolved @ evolved.T),
        "link_cosine": unit(w @ w.T),
    }
    return result, stats


def ranked(score, triples):
    a, p, n = triples
    diff = score[a, p] - score[a, n]
    return float((1 + np.sign(diff).mean()) / 2)


def stress(labels, flag, matrix, cutoff):
    """Return within-panel counts stratified by membership at ONE global cutoff."""
    same = labels[:, None] == labels
    both = flag[:, None] & flag
    neither = ~flag[:, None] & ~flag
    diagonal = np.eye(len(labels), dtype=bool)
    for group, mask in (
        ("genuine_covered", same & both & ~diagonal),
        ("genuine_absent", same & neither & ~diagonal),
        ("impostor_both", ~same & both),
        ("impostor_one", ~same & ~(both | neither)),
        ("impostor_neither", ~same & neither),
    ):
        yield {
            "group": group,
            "accepted": int((matrix[mask] >= cutoff).sum()),
            "pairs": int(mask.sum()),
        }


class StratifiedRates(RateCheck):
    """Expose the gallery-specific calibration decision after calibration is complete."""

    def thresholds(self):
        if self._next < CALIBRATION:
            raise ValueError("Incomplete calibration")
        return {key: row["threshold"] for key, row in self._cutoffs.items()}


def run(root: Path, output: Path, loader=load):
    if output.exists():
        raise FileExistsError(output)
    _, (views, external) = loader(root)
    rng = np.random.default_rng(PANEL_SEED)
    panels, donors = [rng.permutation(2000).reshape(PANELS, 80) for _ in range(2)]
    labels = np.repeat(np.arange(80), 12)
    present = labels < 40
    checks = {pool: StratifiedRates(METHODS) for pool in POOLS}
    rankings, geometry, flips, groups = [], [], [], []
    for i, (people, other, donor) in enumerate(zip(panels, rotate(panels), donors, strict=True)):
        q = views[people, :12].reshape(-1, 512).astype(np.float64)
        triples = matched(q @ q.T, labels)["nearest"]
        for pool, ref in (
            ("covered", views[people, 12:]),
            ("external", external[donor]),
            ("half", views[np.r_[people[:40], other[40:]], 12:]),
        ):
            values, info = scores(q, ref.reshape(-1, 512).astype(np.float64))
            checks[pool].add(i, values, labels)
            geometry.append({"panel": i + 1, "pool": pool, **info})
            for name, matrix in values.items():
                rankings.append(
                    {
                        "panel": i + 1,
                        "pool": pool,
                        "method": name,
                        "triples": triples.shape[1],
                        "accuracy": ranked(matrix, triples),
                    }
                )
            if pool == "half":
                complement = views[np.r_[people[40:], other[40:]], 12:].reshape(-1, 512)
                second, _ = scores(q, complement.astype(np.float64))
                for row in crossover(triples, present, values, second):
                    flips.append({"panel": i + 1, **row})
                del second
                if i >= CALIBRATION:
                    for name, cutoff in checks[pool].thresholds().items():
                        for row in stress(labels, present, values[name], cutoff):
                            groups.append({"panel": i + 1, "method": name, **row})
            del values
        print(f"Audited panel {i + 1}/{PANELS}", flush=True)
    output.mkdir(parents=True)
    for key, table in (
        ("geometry", geometry),
        ("rankings", rankings),
        ("crossover", flips),
        ("strata", groups),
    ):
        _write(output / f"{key}.csv", table)
    rates = [{"pool": pool, **row} for pool, check in checks.items() for row in check.results()]
    _write(output / "rates.csv", rates)
    summary = []
    for name in METHODS:
        rows = [r for r in flips if r["method"] == name]
        metrics = {"method": name}
        for pool in POOLS:
            metrics[f"{pool}_rank"] = np.mean(
                [r["accuracy"] for r in rankings if r["pool"] == pool and r["method"] == name]
            )
            row = next(r for r in rates if r["pool"] == pool and r["method"] == name)
            metrics.update({f"{pool}_{k}": row[k] for k in ("tar", "far")})
        for key in ("genuine_only", "impostor_only"):
            metrics[key] = np.mean([r[key] for r in rows])
        for field in (
            "triples",
            "follows_coverage",
            "opposes_coverage",
            "always_right",
            "always_wrong",
            "any_ties",
        ):
            metrics[field] = sum(r[field] for r in rows)
        summary.append(metrics)
    _write(output / "summary.csv", summary)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path("runs/face-connectivity-v1"))
    parser.add_argument("--output", type=Path, default=Path("runs/face-review-v1/paths"))
    run(**vars(parser.parse_args()))


if __name__ == "__main__":
    main()
