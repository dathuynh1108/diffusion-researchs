"""Predict held-out embeddings from signed two-view enrollment, with frozen encoders."""

import argparse
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch

from ..artifacts import write_json
from . import pose_path, pose_turn
from .connectivity_data import CHECKPOINT_SHA256
from .connectivity_eval import _write
from .pose_data import MBF, ROOT
from .pose_fei_local import GEOMETRY, RGB
from .pose_templates import unit
from .score import require

SEED = 8741
FEI = {
    "MBF": ("fei_data", "7baaa48bc4023d22b7838557e3f596f57903ccd5f2c95185b15ef1be092010db"),
    "A0_frozen": ("fei_local", "ae8a7fb201e65821c153224e5d98a686a5cf304bc7e319c591ea38b428b4607b"),
}


def donors(n):
    """Exhaust each person's other donors once without inspecting any embeddings."""
    require(n >= 2, "Need an impostor")
    order = np.random.default_rng(SEED).permutation(n)
    for step in range(1, n):
        ids = np.empty_like(order)
        ids[order] = np.roll(order, step)
        yield ids


def matched_motion(center, own, source):
    """Use the donor direction tangent to this gallery center at the recipient norm."""
    pole = unit(center)
    direction = source - pole * (source * pole).sum(1, keepdims=True)
    return unit(direction) * np.linalg.norm(own, axis=1, keepdims=True)


def predictions(left, right, position):
    """One gallery per rule, identical for every query at the supplied position."""
    require(0 < abs(position) <= 1, "Expected a nonzero clipped position")
    center, motion = (left + right) / 2, (right - left) / 2
    endpoint = left if position < 0 else right
    shared = (motion.sum(0) - motion) / (len(motion) - 1)
    own = unit(center + position * motion)
    if abs(position) == 1:
        require(np.allclose(own, endpoint, atol=1e-12, rtol=0), "Endpoint identity failed")
        own = endpoint
    return {
        "own": own,
        "mean": unit(center),
        "endpoint": endpoint,
        "reversed": unit(center - position * motion),
        "shared": unit(center + position * shared),
        "shared_matched": unit(center + position * matched_motion(center, motion, shared)),
    }


def evaluate(query, left, right, position):
    """Score the full roster, then use the diagonal only for evaluation."""
    galleries = predictions(left, right, position)
    values = {key: pose_turn.stats(query @ g.T) for key, g in galleries.items()}
    values["best"] = pose_turn.stats(np.maximum(query @ left.T, query @ right.T))
    center, motion = (left + right) / 2, (right - left) / 2
    wrong = []
    for ids in donors(len(left)):
        delta = matched_motion(center, motion, motion[ids])
        wrong.append(pose_turn.stats(query @ unit(center + position * delta).T))
    # Average outcomes after ranking each gallery, never the templates or scores.
    values["wrong"] = np.mean(wrong, axis=0)
    return values, np.stack(wrong)


def cases(z, dataset):
    """Yield an angle or ordinal pair, capture direction, signed position and images."""
    if dataset == "Pointing":
        require(z.shape[1:3] == (2, 13), "Expected two ordered series")
        for series in (0, 1):
            for pan in (-90, -75, -45, -30, 30, 45, 75, 90):
                q = z[:, 1 - series, (pan + 90) // 15]
                position = float(np.clip(pan / 60, -1, 1))
                side = "A_to_B" if series == 0 else "B_to_A"
                yield str(abs(pan)), side, pan, position, q, z[:, series, 2], z[:, series, 10]
    elif dataset == "FEI":
        require(z.shape[1] == 10, "Expected ten ordered views")
        for view in (1, 3, 8, 10):
            position = float(np.clip((view - 5.5) / 3.5, -1, 1))
            pair = "3_8" if view in (3, 8) else "1_10"
            yield pair, "ordinal", view, position, z[:, view - 1], z[:, 1], z[:, 8]
    else:
        raise ValueError("Unknown dataset")


def paired(parts, delta_ix):
    """Average repeated decisions within a person before paired resampling."""
    own = np.stack([v["own"] for v, _ in parts])
    for control in parts[0][0]:
        if control == "own":
            continue
        reference = np.stack([v[control] for v, _ in parts])
        for col, metric in ((0, "rank1"), (1, "genuine"), (3, "margin")):
            diff = (own[:, :, col] - reference[:, :, col]).mean(0)
            lo, hi = np.quantile(diff[delta_ix].mean(1), [0.025, 0.975])
            wins, losses = int((diff > 1e-12).sum()), int((diff < -1e-12).sum())
            row = {
                "control": control,
                "metric": metric,
                "own_minus_control": float(diff.mean()),
                "people_better": wins,
                "people_worse": losses,
                "people_tied": len(diff) - wins - losses,
                "lo": lo,
                "hi": hi,
                "donor_min_delta": None,
                "donor_max_delta": None,
            }
            if control == "wrong":
                delta = own[:, :, col].mean() - np.stack([w[:, :, col] for _, w in parts]).mean(
                    (0, 2)
                )
                row.update(donor_min_delta=delta.min(), donor_max_delta=delta.max())
            yield row


def analyze(z, dataset, model):
    groups, detail, summary, comparisons = defaultdict(list), [], [], []
    meta = {"dataset": dataset, "model": model, "people": len(z)}
    for pair, direction, view, position, q, left, right in cases(z, dataset):
        scores, wrong = evaluate(q, left, right, position)
        groups[pair].append((scores, wrong))
        if dataset == "Pointing":
            groups["inside" if abs(position) < 1 else "outside"].append((scores, wrong))
        for method, block in scores.items():
            detail.append(
                {
                    **meta,
                    "direction": direction,
                    "view": view,
                    "position": position,
                    "method": method,
                    "correct": block[:, 0].sum(),
                    "margin": block[:, 3].mean(),
                }
            )
    ix = np.random.default_rng(SEED + 1).integers(len(z), size=(10000, len(z)))
    for pair, parts in groups.items():
        key = {**meta, "condition": pair, "decisions": len(parts) * len(z)}
        for method in parts[0][0]:
            rows = np.concatenate([v[method] for v, _ in parts])
            rank, match, other, margin = rows.mean(0)
            summary.append(
                {
                    **key,
                    "method": method,
                    "correct": rows[:, 0].sum(),
                    "rank1": rank,
                    "genuine": match,
                    "impostor": other,
                    "hardest": match - margin,
                    "margin": margin,
                }
            )
        comparisons.extend({**key, **r} for r in paired(parts, ix))
    return summary, comparisons, detail


def run(output):
    if output.exists():
        raise FileExistsError(output)
    torch.set_num_threads(2)
    tables = ([], [], [])
    images = pose_turn.crops()
    mbf, version = pose_turn.mbf_net()
    for name, net, device in (("MBF", mbf, "cpu"), ("A0_frozen", pose_turn.frozen_model(), "cuda")):
        vectors = unit(pose_turn.encode(images, net, device).astype(np.float64))
        pointing = vectors.reshape(15, 2, 13, 512)
        folder, digest = FEI[name]
        fei, _, info = pose_path.data(ROOT / folder)
        require(
            info["sha256"] == digest
            and info["geometry_sha256"] == GEOMETRY
            and info["ordered_rgb_hashes_sha256"] == RGB,
            "Unexpected FEI cache",
        )
        for dataset, z in (("Pointing", pointing), ("FEI", fei)):
            for table, rows in zip(tables, analyze(z, dataset, name), strict=True):
                table.extend(rows)
            print("Scored", dataset, name, flush=True)
    output.mkdir(parents=True)
    for filename, rows in zip(("scores", "paired", "views"), tables, strict=True):
        _write(output / (filename + ".csv"), rows)
    write_json(
        output / "metadata.json",
        {
            "pointing_archive_sha256": pose_turn.source.DIGEST,
            "fei_features_sha256": {name: item[1] for name, item in FEI.items()},
            "a0_checkpoint_sha256": CHECKPOINT_SHA256,
            "mbf_weights_sha256": MBF,
            "donor_seed": SEED,
            "bootstrap_seed": SEED + 1,
            "bootstrap_draws": 10000,
            "torch": str(torch.__version__),
            "onnxruntime": version,
            "numpy": np.__version__,
        },
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--output", type=Path, required=True)
    run(**vars(p.parse_args()))
