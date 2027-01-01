"""Fixed λ=100 MUCT transfer from A0 to the matched 77-epoch U and Cut arms."""

import argparse
import copy
import csv
import hashlib
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import torch

from . import (
    camera_scores,
    image_export,
    image_extract,
    image_train,
    metric_study,
    pose_augment,
)
from . import channel_transfer as channel
from . import transfer_features as layers
from .quality_alignment import _unit

ARMS = ("U", "Cut")
STRENGTH = 100
KEYS = ("z", "u11")


@torch.inference_mode()
def _extract(cpu, pixels, fit, device):
    model = copy.deepcopy(cpu).to(device)
    train = pixels[fit]
    streams, errors = [], {}
    for name in layers.VIEWS:
        # Only original images are evaluated outside the fitting split.
        rgb = pixels if name == "orig" else pose_augment.transform(train, name)
        arrays = layers._stream(model, rgb, device)
        check = layers._cpu_replay(cpu, rgb, arrays)
        for key in KEYS:
            field = f"cpu_{key}_max_relative_l2"
            errors[field] = max(errors.get(field, 0), check[field])
        streams.append({key: arrays[key] for key in KEYS})
    saved = streams[0].copy()
    for key in KEYS:
        saved["extra_" + key] = np.stack([s[key] for s in streams[1:]], axis=1)
    return saved, errors


def cache(runs, device):
    root = runs / "quality/otherlayers"
    if root.exists():
        raise FileExistsError(root)
    pixels = layers._crops(runs, "muct")
    rgb_sha = hashlib.sha256(pixels).hexdigest()
    fit = channel.split("muct")[0]
    audit = []
    root.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=root.parent, prefix=".otherlayers-") as tmp:
        stage = Path(tmp)
        for seed in image_train.SEEDS:
            folder = runs / "graph_full/results" / f"seed-{seed}"
            models = image_extract._models(folder, seed)
            for arm in ARMS:
                arrays, errors = _extract(models.pop(arm).eval(), pixels, fit, device)
                path = stage / f"{arm}-{seed}.npz"
                layers._save(path, arrays)
                audit.append(
                    dict(
                        arm=arm,
                        seed=seed,
                        device=str(device),
                        checkpoint=image_train.sha(folder / arm / "final.pt"),
                        rgb_sha256=rgb_sha,
                        features=image_train.sha(path),
                        original=len(pixels) * 10,
                        augmented=len(fit) * 20,
                        cpu_checked=8 * len(layers.VIEWS),
                        **errors,
                    )
                )
                print("Encoded", arm, seed, errors, flush=True)
            del models
        metric_study._save(stage / "audit.csv", audit)
        stage.rename(root)


def _load(runs, row):
    arm, seed = row["arm"], int(row["seed"])
    source = runs / "graph_full/results" / f"seed-{seed}" / arm / "final.pt"
    path = runs / "quality/otherlayers" / f"{arm}-{seed}.npz"
    if (
        image_train.sha(path) != row["features"]
        or image_train.sha(source) != row["checkpoint"]
    ):
        raise ValueError("Mismatched feature cache or checkpoint")
    with np.load(path, allow_pickle=False) as data:
        z = image_export._checked(data["z"], (276, 10, 512))
        a = image_export._checked(data["extra_z"], (69, 2, 10, 512))
        u, b = data["u11"], data["extra_u11"]
    for x, target in ((u, z), (b, a)):
        if x.shape != target.shape or x.dtype != np.float32 or not np.isfinite(x).all():
            raise ValueError("Unexpected final channel means")
    return (_unit(z), u.astype(float)), (_unit(a), b.astype(float))


def _evaluate(original, augmented, splits, weights):
    train, val, test = splits
    fit = tuple(
        np.concatenate((x[train, None], a), axis=1)
        for x, a in zip(original, augmented, strict=True)
    )
    mask = channel.layout("muct", None)[1]
    for method in channel.PRIMARY:
        model = channel.fit(*fit, method)
        scores = []
        for ix in (val, test):
            vectors = model.encode(original[0][ix], original[1][ix], STRENGTH)
            scores.append(channel.pairs(vectors, mask))
        area, cut, strict = channel.calibrate(scores[0])
        values = channel.measure(scores[1], weights, cut, strict)
        yield (
            dict(
                method=method,
                strength=STRENGTH,
                val_log_tar=area,
                cut=cut,
                strict=strict,
                genuine=len(test) * mask.sum(),
                impostors=len(test) * (len(test) - 1) * mask.sum(),
                **dict(zip(channel.MEASURES, values[:, 0], strict=True)),
            ),
            values,
        )


def _summaries(arm, draws):
    scores = [
        dict(arm=arm, method=k, **channel.summary(np.mean(v, axis=0)))
        for k, v in draws.items()
    ]
    # Identical identity weights and seed order, with each validation cut fixed.
    delta = np.subtract(draws["channel"], draws["matched"])
    effect = dict(
        arm=arm,
        method="channel",
        other="matched",
        positive_seeds=int((delta[:, 0, 0] > 0).sum()),
        **channel.summary(delta.mean(axis=0)),
    )
    return scores, effect


def run(runs, out):
    if out.exists():
        raise FileExistsError(out)
    with (runs / "quality/otherlayers/audit.csv").open(encoding="utf-8") as f:
        audit = list(csv.DictReader(f))
    if [(int(r["seed"]), r["arm"]) for r in audit] != [
        (s, a) for s in image_train.SEEDS for a in ARMS
    ]:
        raise ValueError("Need both arms for every seed")
    splits = channel.split("muct")
    weights = camera_scores._draws(len(splits[1]), len(splits[2]), 2000, 8103, 5)[1]
    scores, effects, points = [], [], []
    for arm in ARMS:
        draws = {key: [] for key in channel.PRIMARY}
        for row in audit:
            if row["arm"] != arm:
                continue
            original, augmented = _load(runs, row)
            for point, values in _evaluate(original, augmented, splits, weights):
                points.append(dict(arm=arm, seed=row["seed"], **point))
                draws[point["method"]].append(values)
        rows, effect = _summaries(arm, draws)
        scores.extend(rows)
        effects.append(effect)
        print(arm, effect, flush=True)
    out.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=out.parent) as tmp:
        stage = Path(tmp)
        for name, rows in (
            ("audit", audit),
            ("points", points),
            ("scores", scores),
            ("effects", effects),
        ):
            metric_study._save(stage / f"{name}.csv", rows)
        stage.rename(out)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--runs", type=Path, default=Path("runs"))
    parser.add_argument("--device", type=torch.device, default="mps")
    parser.add_argument(
        "--cache", action="store_true", help="Extract MUCT features only"
    )
    parser.add_argument(
        "--out", type=Path, default=Path("face/reports/digiface/transfer/backbones")
    )
    args = parser.parse_args()
    torch.set_num_threads(2)
    if args.cache:
        cache(args.runs, args.device)
    else:
        run(args.runs, args.out)
