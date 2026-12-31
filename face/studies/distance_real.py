"""Cross-domain E3–E5 pilot on a private MS1MV2 subset with a frozen DigiFace encoder."""

import argparse
import hashlib
from pathlib import Path

import numpy as np

from ..artifacts import write_json
from .connectivity import edges
from .connectivity_data import CHECKPOINT_SHA256
from .connectivity_eval import _write
from .connectivity_rates import _calibrate, _tail
from .distance_mechanism import components
from .distance_real_data import SEED as SAMPLING_SEED
from .distance_real_data import SOURCE_SHA256
from .distance_study import NEG, evaluate, scores, summary
from .distance_swap import measure
from .routing import cutoff, support
from .routing_replication import SEED
from .score import read, require

POOLS = ("covered", "half", "opposite", "external")


def data(root):
    meta = read(root / "metadata.json")
    require(meta["checkpoint_sha256"] == CHECKPOINT_SHA256, "Different encoder")
    require(meta["source_sha256"] == SOURCE_SHA256, "Different private source")
    require(
        meta["sampling_seed"] == SAMPLING_SEED
        and meta["sampled_ids"] == 3200
        and meta["views_per_id"] == 20
        and meta["unique_images"] == 64000,
        "Different sample protocol",
    )
    z = np.load(root / "embeddings.npy", allow_pickle=False)
    require(
        z.shape == (3200, 20, 512)
        and z.dtype == np.float32
        and hashlib.sha256(z).hexdigest() == meta["sha256"]
        and np.all(np.abs(np.linalg.norm(z, axis=-1) - 1) < 1e-5),
        "Unexpected real-image cache",
    )
    return z[:1600], z[1600:], meta


def all_scores(query, refs, k=30):
    values = scores(query, refs, k)
    w, g, _ = edges(query, refs, k)
    for key, matrix in components(w, g).items():
        if key in values:
            require(
                np.allclose(matrix, values[key], atol=1e-10, rtol=1e-10), "Distance disagreement"
            )
        else:
            values[key] = matrix
    return values


def fit(views):
    """Fit the gate on unrelated views and all method cutoffs on represented views."""
    panels = np.random.default_rng(SEED).permutation(1600).reshape(10, 160)
    total = len(panels) * int(NEG.sum())
    negative_support = []
    tails = {}
    for i, ids in enumerate(panels, 1):
        query = views[ids[:80], :12].reshape(-1, 512).astype(np.float64)
        refs = views[ids[:80], 12:].reshape(-1, 512).astype(np.float64)
        donors = views[ids[80:], 12:].reshape(-1, 512).astype(np.float64)
        negative_support.append(support(query, donors))
        for m, matrix in all_scores(query, refs).items():
            require(np.isfinite(matrix).all(), "Non-finite calibration scores")
            tails.setdefault(m, []).append(_tail(matrix[NEG], total // 1000))
        print(f"Real calibration {i}/{len(panels)}", flush=True)
    observations = np.concatenate(negative_support)
    gate = cutoff(observations)
    rates = [{"method": m, **_calibrate(parts, total)} for m, parts in tails.items()]
    return rates, {
        "gate": gate,
        "external_passes": int((observations >= gate).sum()),
        "external_endpoints": len(observations),
        "panel_seed": SEED,
    }


def run(root, output, device):
    if output.exists():
        raise FileExistsError(output)
    cal, evaluation, meta = data(root)
    rates, settings = fit(cal)
    thresholds = {r["method"]: r["threshold"] for r in rates}
    rows, cross = evaluate(evaluation, thresholds, all_scores, POOLS, gate=settings["gate"])
    swap = measure(evaluation, device, decompose=True)
    output.mkdir(parents=True)
    _write(output / "calibration.csv", rates)
    _write(output / "panels.csv", rows)
    _write(output / "crossover.csv", cross)
    _write(output / "summary.csv", list(summary(rows)))
    _write(output / "swap.csv", swap)
    write_json(output / "metadata.json", {**settings, "swap_device": device, "extraction": meta})


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root", type=Path, default=Path("runs/face-distance-v1/real_data"))
    p.add_argument("--output", type=Path, default=Path("runs/face-distance-v1/real"))
    p.add_argument("--device", choices=("cuda", "cpu"), default="cuda")
    run(**vars(p.parse_args()))
