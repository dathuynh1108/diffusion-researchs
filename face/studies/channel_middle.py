"""Post hoc MUCT middle-light transfer with the locked endpoint-only channel fit.

The same 100 test people, 2000 bootstrap draws, and fixed main-study thresholds
are used for the pooled pairs and the subset with identical camera labels.
"""

import argparse
import copy
import csv
import hashlib
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch

from . import (
    camera_scores,
    channel_transfer,
    image_fit_data,
    image_train,
    metric_study,
    pose_middle,
    pose_transfer,
    quality_features,
    transfer_features,
)
from .quality_alignment import _unit

REPORT = Path(__file__).resolve().parents[1] / "reports/digiface"


def _record(path, **filters):
    with path.open(encoding="utf-8") as f:
        (row,) = (
            r
            for r in csv.DictReader(f)
            if all(r[k] == str(value) for k, value in filters.items())
        )
    return row


def _replay(data, work):
    crops, mobile = pose_middle._baseline(work)
    owners, pixels, vectors, audit = pose_middle._extract(
        data, pose_middle._sessions(data), crops, mobile
    )
    base = work / "middle"
    audit["owners"] = pose_middle._digest(base / "owners.npy", owners, replay=True)
    audit["mobile"] = pose_middle._digest(base / "mobile.npy", vectors, replay=True)
    if len(np.unique(owners)) != 199 or pixels.shape != (199, 5, 112, 112, 3):
        raise ValueError("Unexpected middle-light layout")
    return owners, pixels, audit


def _verify(runs, seed, audit):
    base = runs / "multiview/middle"
    folder = runs / f"graph_full/results/seed-{seed}"
    ref = base / f"seed-{seed}.npy"
    checkpoint = image_train.sha(folder / "A0/final.pt")
    vector_hash = image_train.sha(ref)
    expected = {**audit, "checkpoint": checkpoint, "vectors": vector_hash}
    for path in (base / "audit.csv", REPORT / "pose/middle/audit.csv"):
        record = _record(path, seed=seed)
        if any(record[k] != str(v) for k, v in expected.items()):
            raise ValueError("Middle-light provenance mismatch")
    layers = _record(REPORT / "transfer/layers/audit.csv", panel="muct", seed=seed)
    digest = image_train.sha(runs / f"quality/layers/muct-{seed}.npz")
    if layers["features"] != digest or layers["checkpoint"] != checkpoint:
        raise ValueError("Unexpected endpoint features or checkpoint")
    return folder, np.load(ref, allow_pickle=False)


def _stream(model, pixels, device):
    # The existing streamer groups ten images per row. Pad the odd final
    # five-image row and drop the padding before replay checks and scoring.
    count = len(pixels)
    if count % 2:
        pixels = np.concatenate((pixels, pixels[-1:]))
    packed = pixels.reshape(len(pixels) // 2, 10, *pixels.shape[2:])
    arrays = transfer_features._stream(model, packed, device)
    return {
        key: value.reshape(len(pixels), 5, -1)[:count] for key, value in arrays.items()
    }


@torch.inference_mode()
def _features(runs, seed, pixels, audit, device):
    folder, ref = _verify(runs, seed, audit)
    cpu = image_fit_data._encoder(folder, seed, "A0").eval()
    arrays = _stream(copy.deepcopy(cpu).to(device), pixels, device)
    errors = transfer_features._cpu_replay(cpu, pixels, arrays)
    delta = quality_features._compare(ref, arrays["z"])
    row = {
        "seed": seed,
        "device": str(device),
        "images": audit["images"],
        "endpoint_images_exact": audit["endpoint_images_exact"],
        "complete_people": audit["complete_people"],
        "rgb_sha256": hashlib.sha256(pixels).hexdigest(),
        "reference_max_abs": delta["max_abs"],
        "reference_max_l2": delta["max_l2"],
        "cpu_checked": 8,
        **errors,
    }
    return _unit(arrays["z"]), arrays["u11"].astype(float), row


def _locked(z, u, seed, method):
    train, val, _ = channel_transfer.split("muct")
    model = channel_transfer.fit(z[train], u[train], method)
    record = _record(
        REPORT / "transfer/muct/selection.csv",
        held="all",
        method=method,
        seed=seed,
        strength=100,
        selected=1,
    )
    cuts = float(record["cut"]), float(record["strict"])
    validation = model.encode(z[val, 0], u[val, 0], 100)
    scores = channel_transfer.pairs(validation, np.ones((5, 5), bool))
    area, *actual = channel_transfer.calibrate(scores)
    np.testing.assert_allclose(
        [area, *actual], [float(record["log_tar"]), *cuts], atol=1e-10, rtol=0
    )
    return model, cuts


def _groups(ends, middle):
    """Pool the first-to-middle and last-to-middle ordered camera comparisons."""
    if ends.shape != (len(middle), 10, middle.shape[-1]):
        raise ValueError("Expected one pair of endpoint rows per middle row")
    scores = pose_transfer.score_sets(ends.reshape(len(ends), 2, 5, -1), middle)
    same = np.tile(np.eye(5, dtype=bool).ravel(), 2)
    yield "all", scores
    yield "same", scores[:, :, same]


def _summaries(draws):
    scores, effects = [], []
    for group in ("all", "same"):
        arms = {}
        for method in channel_transfer.PRIMARY:
            values = draws[group, method]
            if set(values) != set(image_train.SEEDS):
                raise ValueError("Missing paired seeds")
            arms[method] = np.stack([values[s] for s in image_train.SEEDS])
            scores.append(
                {
                    "group": group,
                    "method": method,
                    **channel_transfer.summary(arms[method].mean(0)),
                }
            )
        delta = arms["channel"] - arms["matched"]
        effects.append(
            {
                "group": group,
                "positive_seeds": int((delta[:, 0, 0] > 0).sum()),
                **channel_transfer.summary(delta.mean(0)),
            }
        )
    return scores, effects


def run(runs: Path, data: Path, out: Path, device):
    if out.exists():
        raise FileExistsError(out)
    owners, pixels, audit = _replay(data, runs / "multiview")
    _, val, test = channel_transfer.split("muct")
    keep = np.isin(owners, test)
    ids = owners[keep]
    if len(ids) != 100:
        raise ValueError("Unexpected overlap with the original test people")
    weights = camera_scores._draws(len(val), len(ids), 2000, 7903, 5)[1]
    points, checks, draws = [], [], defaultdict(dict)
    for seed in image_train.SEEDS:
        zm, um, row = _features(runs, seed, pixels, audit, device)
        checks.append(row)
        z, u = channel_transfer.features(runs, "muct", seed)
        for method in channel_transfer.PRIMARY:
            model, cuts = _locked(z, u, seed, method)
            ends = model.encode(z[ids, 0], u[ids, 0], 100)
            middle = model.encode(zm[keep], um[keep], 100)
            for group, scores in _groups(ends, middle):
                n, _, k = scores.shape
                values = channel_transfer.measure(scores, weights, *cuts)
                draws[group, method][seed] = values
                points.append(
                    {
                        "seed": seed,
                        "group": group,
                        "method": method,
                        "strength": 100,
                        "cut": cuts[0],
                        "strict": cuts[1],
                        "owners": n,
                        "genuine": n * k,
                        "impostors": n * (n - 1) * k,
                        **dict(
                            zip(channel_transfer.MEASURES, values[:, 0], strict=True)
                        ),
                    }
                )
        print("Verified middle light", seed, flush=True)
    scores, effects = _summaries(draws)
    out.mkdir(parents=True)
    for key, rows in (
        ("audit", checks),
        ("points", points),
        ("scores", scores),
        ("effects", effects),
    ):
        metric_study._save(out / f"{key}.csv", rows)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--runs", type=Path, default=Path("runs"))
    parser.add_argument("--data", type=Path, default=Path("data/face-pose"))
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--device", type=torch.device, default="mps")
    torch.set_num_threads(2)
    run(**vars(parser.parse_args()))
