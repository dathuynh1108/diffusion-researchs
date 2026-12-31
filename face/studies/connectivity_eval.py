"""Reproduce matched ranking and independent unfiltered checks on frozen features."""

import argparse
import csv
import hashlib
from collections import defaultdict
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from ..artifacts import write_json
from .connectivity import (
    CONTROLS,
    GAPS,
    TEMPERATURE,
    K,
    evaluate,
    matched,
    reference_scores,
)
from .connectivity_data import ARCHIVE_SHA256, CHECKPOINT_SHA256, SEED
from .connectivity_rates import PANELS, RateCheck
from .positive_eval import _digest
from .score import read, require

PANEL_SEED = 2030
DRAW_SEED = 2031
DRAWS = 10_000
GALLERIES = ("covered", "external")
SETS = ("nearest", "all", "tight", "bracket", "tight_bracket")


def load(root):
    meta = read(root / "metadata.json")
    require(
        meta["checkpoint_sha256"] == CHECKPOINT_SHA256
        and meta["archive_sha256"] == ARCHIVE_SHA256
        and meta["sampling_seed"] == SEED
        and meta["unique_source_ids_checked"] == 7000
        and meta["unique_decoded_images_checked"] == 120800,
        "Unexpected panel provenance",
    )
    path = root / "embeddings.npz"
    require(_digest(path) == meta["embeddings_sha256"], "Cache and metadata disagree")
    with np.load(path, allow_pickle=False) as data:
        arrays = []
        for key, views in (("views", 20), ("external", 8)):
            z = data[key]
            require(
                z.shape == (2000, views, 512)
                and z.dtype == np.float32
                and hashlib.sha256(z).hexdigest() == meta[key]["sha256"]
                and np.all(np.abs(np.linalg.norm(z, axis=2) - 1) < 1e-5),
                f"Invalid {key}",
            )
            arrays.append(z)
    return meta, arrays


def summarize(records):
    groups = defaultdict(list)
    for row in records:
        groups[row["gallery"], row["set"], row["method"]].append(row)
    rng = np.random.default_rng(DRAW_SEED)
    draws = rng.integers(PANELS, size=(DRAWS, PANELS))
    estimates, summary = {}, []
    for key, group in groups.items():
        require([row["panel"] for row in group] == list(range(1, PANELS + 1)), "Lost panel")
        values = np.array([row["accuracy"] for row in group])
        point = values.mean()
        sampled = values[draws].mean(axis=1)
        lo, hi = np.quantile(sampled, [0.025, 0.975])
        estimates[key] = (point, sampled)
        gallery, subset, method = key
        totals = {
            name: sum(row[name] for row in group)
            for name in ("triples", "wins", "ties", "corrected", "lost")
        }
        summary.append(
            {
                "gallery": gallery,
                "set": subset,
                "method": method,
                **totals,
                "accuracy": point,
                "low": lo,
                "high": hi,
                "pooled": (totals["wins"] + 0.5 * totals["ties"]) / totals["triples"],
                **{
                    name: float(np.mean([row[name] for row in group]))
                    for name in ("correction", "preservation")
                },
            }
        )
    contrasts, errors = [], []
    for gallery in GALLERIES:
        primary, boots = estimates[gallery, "nearest", "h3"]
        for method in CONTROLS:
            baseline, ref = estimates[gallery, "nearest", method]
            delta = primary - baseline
            low, high = np.quantile(boots - ref, [0.025, 0.975])
            errors.append(np.abs(boots - ref - delta))
            contrasts.append(
                {
                    "gallery": gallery,
                    "method": "h3",
                    "control": method,
                    "delta": delta,
                    "low": low,
                    "high": high,
                }
            )
    radius = np.quantile(np.max(errors, axis=0), 0.95)
    for row in contrasts:
        row.update(simultaneous_low=row["delta"] - radius, simultaneous_high=row["delta"] + radius)
    return summary, contrasts


def _write(path, rows):
    with path.open("x", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator="\n")
        w.writeheader()
        w.writerows(rows)


def run(root, output):
    if output.exists():
        raise FileExistsError(output)
    meta, (views, other) = load(root)
    rng = np.random.default_rng(PANEL_SEED)
    endpoints, donors = [rng.permutation(2000).reshape(PANELS, 80) for _ in range(2)]
    labels = np.repeat(np.arange(80), 12)
    checks = {key: RateCheck() for key in GALLERIES}
    coverage, records, swaps = [], [], []
    for panel, (subject, donor) in enumerate(zip(endpoints, donors, strict=True)):
        query = views[subject, :12].reshape(-1, 512).astype(np.float64)
        triples = matched(query @ query.T, labels)
        require(set(triples) == set(SETS), "Empty matching stratum")
        for index, gallery in enumerate(GALLERIES):
            reference = views[subject, 12:] if gallery == "covered" else other[donor]
            seed = 10000 + 2 * panel + index
            scores, stats = reference_scores(
                query, reference.reshape(-1, 512).astype(np.float64), seed
            )
            swaps.append({"panel": panel + 1, "gallery": gallery, "seed": seed, **stats})
            checks[gallery].add(panel, scores, labels)
            for subset in SETS:
                counts, rows = evaluate(scores, triples[subset])
                ids = {"panel": panel + 1, "set": subset}
                require(
                    min(counts["direct_wrong"], counts["direct_right"]) > 0, "Missing direction"
                )
                if not index:
                    coverage.append({**ids, **counts})
                if "bracket" in subset:
                    require(counts["direct_right"] * 2 == counts["triples"], "Unbalanced bracket")
                for row in rows:
                    records.append({**ids, "gallery": gallery, **row})
            del scores
        print(f"Completed panel {panel + 1}/{PANELS}", flush=True)
    rates = [
        {"gallery": gallery, **row} for gallery, check in checks.items() for row in check.results()
    ]
    metrics, contrasts = summarize(records)
    output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=output.parent) as temp:
        dest = Path(temp)
        for name, table in (
            ("metrics", metrics),
            ("contrasts", contrasts),
            ("coverage", coverage),
            ("panels", records),
            ("swaps", swaps),
            ("rates", rates),
        ):
            _write(dest / (name + ".csv"), table)
        write_json(
            dest / "metadata.json",
            {
                "features": meta,
                "scoring_numpy": np.__version__,
                "panels": PANELS,
                "panel_seed": PANEL_SEED,
                "bootstrap_seed": DRAW_SEED,
                "draws": DRAWS,
                "match_widths": GAPS,
                "k": K,
                "temperature": TEMPERATURE,
                "primary": "nearest",
                "primary_contrasts": len(contrasts),
            },
        )
        dest.rename(output)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path("runs/face-connectivity-v1"))
    parser.add_argument("--output", type=Path, default=Path("runs/face-connectivity-v1/results"))
    run(**vars(parser.parse_args()))


if __name__ == "__main__":
    main()
