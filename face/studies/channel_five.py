"""Post hoc MUCT channel regression with the same 50 fitting images as WCCN."""

import argparse
import copy
from collections import defaultdict
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import torch

from . import (
    camera_scores,
    channel_budget,
    image_fit_data,
    image_train,
    metric_study,
    pose_augment,
    quality_features,
    transfer_features,
    transfer_views,
)
from . import channel_conditions as prior
from . import channel_transfer as ct
from .quality_alignment import _unit

ADDED = ("shift", "brightness")
REPORT = prior.REPORT


@torch.inference_mode()
def _extract(cpu, pixels, reference, device):
    model = copy.deepcopy(cpu).to(device)
    streams, errors = [], {}
    for method in ADDED:
        rgb = pose_augment.transform(pixels, method)
        parts = transfer_features._stream(model, rgb, device)
        replay = transfer_features._cpu_replay(cpu, rgb, parts)
        delta = quality_features._compare(
            reference[method].reshape(parts["z"].shape), parts["z"]
        )
        errors[method + "_max_l2"] = delta["max_l2"]
        for k, v in replay.items():
            errors[k] = max(errors.get(k, 0.0), v)
        streams.append(parts)
    return {
        k: np.stack([batch[k] for batch in streams], axis=1) for k in ("z", "u11")
    }, errors


def cache(runs: Path, out: Path, device):
    folder = runs / "quality/five-views"
    if folder.exists() or (out / "audit.csv").exists():
        raise FileExistsError("Five-view fit cache already exists")
    pixels = transfer_features._crops(runs, "muct")[ct.split("muct")[0]]
    audit = []
    with TemporaryDirectory(dir=folder.parent, prefix=".five-") as tmp:
        stage = Path(tmp)
        for seed in image_train.SEEDS:
            source = runs / f"graph_full/results/seed-{seed}"
            cpu = image_fit_data._encoder(source, seed, "A0").eval()
            old = runs / f"quality/views/{seed}.npz"
            views = transfer_views._read(old)
            arrays, errors = _extract(cpu, pixels, views, device)
            path = stage / f"{seed}.npz"
            transfer_features._save(path, arrays)
            audit.append(
                {
                    "seed": seed,
                    "device": str(device),
                    "fit": len(pixels),
                    "reference_checked": len(pixels) * 10 * len(ADDED),
                    "cpu_checked": 8 * len(ADDED),
                    "checkpoint": image_train.sha(source / "A0/final.pt"),
                    "views": image_train.sha(old),
                    "features": image_train.sha(path),
                    **errors,
                }
            )
            print(seed, errors, flush=True)
        stage.rename(folder)
    out.mkdir(parents=True, exist_ok=True)
    metric_study._save(out / "audit.csv", audit)


def _join(base, extra, train):
    """Only the original image is available at calibration and evaluation."""
    if (
        base.ndim != 4
        or base.shape[1:3] != (3, 10)
        or extra.shape != (len(train), 2, *base.shape[2:])
    ):
        raise ValueError("Expected two additional views per fitting image")
    merged = np.full((len(base), 5, *base.shape[2:]), np.nan)
    merged[:, 0] = base[:, 0]
    merged[train, 1:3] = base[train, 1:]
    merged[train, 3:] = extra
    return merged


def _load(runs, out, seed):
    record = prior.row(out / "audit.csv", seed=seed)
    layers = prior.row(REPORT / "layers/audit.csv", panel="muct", seed=seed)
    path = runs / f"quality/five-views/{seed}.npz"
    if (
        record["features"] != image_train.sha(path)
        or record["views"] != image_train.sha(runs / f"quality/views/{seed}.npz")
        or layers["features"]
        != image_train.sha(runs / f"quality/layers/muct-{seed}.npz")
        or layers["checkpoint"] != record["checkpoint"]
    ):
        raise ValueError("Mismatched fit views or A0 encoder")
    train = ct.split("muct")[0]
    z, u = ct.features(runs, "muct", seed)
    with np.load(path, allow_pickle=False) as archive:
        ze, ue = archive["z"], archive["u11"]
    if not np.isfinite(ue).all() or not np.allclose(
        np.linalg.norm(ze, axis=-1), 1, rtol=0, atol=1e-6
    ):
        raise ValueError("Invalid cached transforms")
    return _join(z, _unit(ze), train), _join(u, ue, train)


def _methods(runs, seed, data, model, record):
    test = ct.split("muct")[2]
    z, u = data
    x = model.encode(z[test, 0], u[test, 0], record["strength"])
    info = {
        "strength": record["strength"],
        "cut": record["cut"],
        "strict": record["strict"],
        "val_log_tar": record["log_tar"],
    }
    yield "channel_50", ct.pairs(x, ct.layout("muct", None)[2]), info
    for method, scores, info, _ in channel_budget._replays(runs, seed):
        if method in ("channel", "all"):
            yield method, scores, info


def _effects(samples):
    for other in ("all", "channel"):
        diff = np.array(samples["channel_50"]) - np.array(samples[other])
        yield {
            "lhs": "channel_50",
            "rhs": other,
            "positive_seeds": int((diff[:, 0, 0] > 0).sum()),
            **ct.summary(diff.mean(axis=0)),
        }


def run(runs, out):
    if (out / "selection.csv").exists():
        raise FileExistsError(out)
    data = {s: _load(runs, out, s) for s in image_train.SEEDS}
    records, models = ct.select("muct", data, None, "channel")
    selected = {r["seed"]: r for r in records if r["selected"]}
    _, val, test = ct.split("muct")
    weights = camera_scores._draws(len(val), len(test), 2000, 8103, 5)[1]
    genuine = len(test) * 25
    impostors = genuine * (len(test) - 1)
    points, samples = [], defaultdict(list)
    for seed in image_train.SEEDS:
        for method, scores, info in _methods(
            runs, seed, data[seed], models[seed], selected[seed]
        ):
            rates = ct.measure(scores, weights, info["cut"], info["strict"])
            samples[method].append(rates)
            stats = {**info, **dict(zip(ct.MEASURES, rates[:, 0], strict=True))}
            if method != "channel_50":
                prior.verify(
                    prior.row(REPORT / "budget/points.csv", method=method, seed=seed),
                    stats,
                )
            points.append(
                {
                    "method": method,
                    "seed": seed,
                    **stats,
                    "genuine": genuine,
                    "impostors": impostors,
                    "tp": round(stats["tar"] * genuine),
                    "fa": round(stats["fmr"] * impostors),
                    "tp_strict": round(stats["tar_strict"] * genuine),
                    "fa_strict": round(stats["fmr_strict"] * impostors),
                }
            )
    rows = []
    for method, draws in samples.items():
        expected = ct.summary(np.mean(draws, axis=0))
        if method != "channel_50":
            prior.verify(
                prior.row(REPORT / "budget/scores.csv", method=method), expected
            )
        rows.append(
            {
                "method": method,
                "fit_views_per_owner": 30 if method == "channel" else 50,
                "draws": len(weights) - 1,
                **expected,
            }
        )
    for name, items in (
        ("selection", [dict(r, method="channel_50") for r in records]),
        ("points", points),
        ("scores", rows),
        ("effects", list(_effects(samples))),
    ):
        metric_study._save(out / f"{name}.csv", items)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--runs", type=Path, default=Path("runs"))
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--cache", action="store_true")
    parser.add_argument("--device", type=torch.device, default="mps")
    args = parser.parse_args()
    torch.set_num_threads(2)
    if args.cache:
        cache(args.runs, args.out, args.device)
    run(args.runs, args.out)
