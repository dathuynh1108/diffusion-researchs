"""Check fixed FEI heads and cutoffs on additional captures of the same people."""

import argparse
import copy
import csv
import hashlib
import json
from collections import defaultdict
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import torch

from . import (
    camera_scores,
    image_fit_data,
    image_train,
    metric_study,
    pose_fei,
    pose_fei_local,
    pose_middle,
    quality_features,
    transfer_features,
)
from . import channel_transfer as study
from .image_batches import _normalize
from .quality_alignment import _unit

REPORT = transfer_features.REPORT.parent
STRENGTH = {"matched": 10, "channel": 30}
BLOCKS = {"01-10": slice(0, 10), "11-12": slice(10, 12), "13-14": slice(12, 14)}
BOOTSTRAP = 8118


def _rows(path):
    with path.open(encoding="utf-8") as source:
        return list(csv.DictReader(source))


def _complete(mask):
    _, _, check = study.split("fei")
    if mask.dtype != bool or mask.shape != (200, 14) or not mask[:, :10].all():
        raise ValueError("Expected the complete FEI reference views")
    return check[mask[check].all(axis=1)]


def _pixels(runs):
    base = runs / "quality/fei"
    previous = json.loads((base / "metadata.json").read_text(encoding="utf-8"))
    if image_train.sha(base / "mask.npy") != previous["mask_sha256"]:
        raise ValueError("FEI mask digest mismatch")
    mask = np.load(base / "mask.npy", allow_pickle=False)
    detector, _ = pose_middle._sessions(pose_fei.ROOT)
    pixels, scores = pose_fei_local.replay(detector)
    if (
        not np.array_equal(mask, scores[..., 0] >= pose_fei.MIN_SCORE)
        or hashlib.sha256(scores).hexdigest() != previous["geometry_sha256"]
        or hashlib.sha256(pixels[mask]).hexdigest() != previous["valid_crop_sha256"]
        or hashlib.sha256(pixels[:, :10].copy()).hexdigest()
        != transfer_features.FEI_RGB
    ):
        raise ValueError("FEI alignment differs from the local feature extraction")
    owners = _complete(mask)
    return owners, pixels[owners]


def _luma(rgb):
    """Image intensity in digital units, and left-right differences per image."""
    y = rgb @ np.array([0.299, 0.587, 0.114], dtype=np.float32)
    left, right = np.split(y, 2, axis=-1)
    gap = left - right[..., ::-1]
    signed = gap.mean(axis=(-2, -1), dtype=float)
    return {
        "intensity": y.mean(axis=(-2, -1), dtype=float),
        "left_minus_right": signed,
        "abs_left_minus_right": np.abs(signed),
        "mirror_mae": np.abs(gap).mean(axis=(-2, -1), dtype=float),
    }


def _photometry(pixels):
    data = {}
    for region, crop in (
        ("whole", pixels),
        ("central", pixels[:, :, 24:96, 24:88]),
    ):
        for key, values in _luma(crop).items():
            data[region + "_" + key] = values
    return data


@torch.inference_mode()
def _extract(cpu, images, device):
    model = copy.deepcopy(cpu).to(device)
    batches = [
        transfer_features._batch(model, _normalize(rgb.to(device)))
        for rgb in torch.from_numpy(images.reshape(-1, 112, 112, 3)).split(96)
    ]
    arrays = {
        key: torch.cat([item[key] for item in batches])
        .cpu()
        .numpy()
        .reshape(len(images), 4, -1)
        for key in batches[0]
    }
    errors = transfer_features._cpu_replay(cpu, images, arrays)
    if not np.isfinite(arrays["u11"]).all():
        raise ValueError("Invalid FEI layer-11 means")
    return {"z": arrays["z"], "u11": arrays["u11"]}, errors


def prepare(runs, device):
    root = runs / "quality/extra"
    if root.exists():
        raise FileExistsError(root)
    owners, pixels = _pixels(runs)
    base = runs / "quality/fei"
    previous = _rows(base / "audit.csv")
    with TemporaryDirectory(dir=root.parent, prefix=".extra-") as temp:
        stage = Path(temp)
        measurements = stage / "intensity.npz"
        transfer_features._save(measurements, {"owners": owners, **_photometry(pixels)})
        audit = []
        for seed in image_train.SEEDS:
            folder = runs / f"graph_full/results/seed-{seed}"
            cpu = image_fit_data._encoder(folder, seed, "A0").eval()
            checkpoint = image_train.sha(folder / "A0/final.pt")
            (prior,) = (r for r in previous if int(r["seed"]) == seed)
            path = base / f"seed-{seed}.npz"
            if (
                image_train.sha(path) != prior["vectors"]
                or checkpoint != prior["checkpoint"]
            ):
                raise ValueError("Original FEI features or checkpoint changed")
            arrays, errors = _extract(cpu, pixels[:, 10:], device)
            with np.load(path, allow_pickle=False) as archive:
                delta = quality_features._compare(
                    archive["orig"][owners, 10:], arrays["z"]
                )
            target = stage / f"seed-{seed}.npz"
            transfer_features._save(target, arrays)
            audit.append(
                {
                    "seed": seed,
                    "device": str(device),
                    "checkpoint": checkpoint,
                    "test_people": 100,
                    "complete_people": len(owners),
                    "views": 4,
                    "reference_checked": len(owners) * 4,
                    "cpu_checked": 8,
                    "features": image_train.sha(target),
                    "intensity": image_train.sha(measurements),
                    **delta,
                    **errors,
                }
            )
            print(seed, len(owners), delta, flush=True)
        metric_study._save(stage / "audit.csv", audit)
        stage.rename(root)


def _frozen(runs, seed, method, z, u, record):
    """Reconstruct the original fit and require the recorded validation results."""
    strength = STRENGTH[method]
    if int(record["selected"]) != 1 or float(record["strength"]) != strength:
        raise ValueError("Unexpected FEI strength")
    train, val, _ = study.split("fei")
    keep, seen, _ = study.layout("fei", None)
    model = study.fit(z[train][:, :, keep], u[train][:, :, keep], method)
    axes = model.residual(z[val, 0][:, keep], u[val, 0][:, keep]) @ model.axes
    validation = _unit(axes * model.scale(strength))
    replay = study.calibrate(study.pairs(validation, seen))
    original = tuple(float(record[k]) for k in ("val_log_tar", "cut", "strict"))
    if not np.allclose(replay, original, rtol=0, atol=1e-12):
        raise ValueError("FEI validation or cutoffs no longer replay")
    if method == "channel":
        path = runs / f"quality/channel-models/fei-{seed}.npz"
        expected = {"matrix": model.matrix(strength), "cut": original[1]}
        with np.load(path, allow_pickle=False) as saved:
            for name in ("B", "mu_u", "mu_z", "matrix", "cut"):
                value = expected[name] if name in expected else getattr(model, name)
                if not np.array_equal(value, saved[name]):
                    raise ValueError("Stored FEI channel coefficients changed")
    return model, original[1], original[2]


def _pairs(left, right):
    """All ordered owner and view products, including every diagonal genuine."""
    n, a, d = left.shape
    if right.ndim != 3 or right.shape[0] != n or right.shape[2] != d:
        raise ValueError("Mismatched FEI owners or feature widths")
    b = right.shape[1]
    product = left.reshape(n * a, d) @ right.reshape(n * b, d).T
    return (
        product.reshape(n, a, n, b)
        .transpose(0, 2, 1, 3)
        .reshape(n, n, a * b)
        .clip(-1, 1)
    )


def _scores(main, extra):
    yield "01-10", _pairs(main[:, :5], main[:, 5:])
    yield "11-12", _pairs(main, extra[:, :2])
    yield "13-14", _pairs(main, extra[:, 2:])


def _counts(scores, cut, strict):
    n, _, k = scores.shape
    same = np.eye(n, dtype=bool)
    return {
        "genuine": n * k,
        "impostors": n * (n - 1) * k,
        "tp": int((scores[same] > cut).sum()),
        "fa": int((scores[~same] > cut).sum()),
        "tp_strict": int((scores[same] > strict).sum()),
        "fa_strict": int((scores[~same] > strict).sum()),
    }


def _appearance(measures, weights):
    blocks = {**BLOCKS, **{str(j + 1): slice(j, j + 1) for j in range(10, 14)}}
    for key, values in measures.items():
        original = values[:, :10].mean(axis=1)
        for label, block in blocks.items():
            avg = values[:, block].mean(axis=1)
            samples = weights @ (avg - original) / len(avg)
            lo, hi = np.quantile(samples[1:], [0.025, 0.975])
            yield {
                "captures": label,
                "measure": key,
                "people": len(avg),
                "mean": avg.mean(),
                "delta_vs_01_10": samples[0],
                "low": lo,
                "high": hi,
            }


def _tables(draws):
    avg = {key: np.mean(rows, axis=0) for key, rows in draws.items()}
    scores, effects, drift = [], [], []
    for label in BLOCKS:
        for method in STRENGTH:
            value = avg[label, method]
            scores.append({"captures": label, "method": method, **study.summary(value)})
        d = np.stack(draws[label, "channel"]) - np.stack(draws[label, "matched"])
        avg[label, "channel_minus_matched"] = d.mean(0)
        effects.append(
            {
                "captures": label,
                "positive_seeds": int((d[:, 0, 0] > 0).sum()),
                **study.summary(d.mean(0)),
            }
        )
    for first, second in (("01-10", "11-12"), ("01-10", "13-14"), ("11-12", "13-14")):
        for method in (*STRENGTH, "channel_minus_matched"):
            change = avg[second, method] - avg[first, method]
            drift.append(
                {
                    "captures": second,
                    "reference": first,
                    "method": method,
                    **study.summary(change),
                }
            )
    return {"scores": scores, "effects": effects, "drift": drift}


def evaluate(runs, out):
    if out.exists():
        raise FileExistsError(out)
    root = runs / "quality/extra"
    owners = _complete(np.load(runs / "quality/fei/mask.npy", allow_pickle=False))
    audit = _rows(root / "audit.csv")
    intensity = root / "intensity.npz"
    if {r["intensity"] for r in audit} != {image_train.sha(intensity)}:
        raise ValueError("FEI intensity cache changed")
    weights = camera_scores._draws(50, len(owners), 2000, BOOTSTRAP, 5)[1]
    with np.load(intensity, allow_pickle=False) as data:
        if not np.array_equal(data["owners"], owners):
            raise ValueError("Mismatched FEI complete-case subset")
        features = {k: data[k] for k in data.files if k != "owners"}
        appearance = list(_appearance(features, weights))
    layers = _rows(transfer_features.REPORT / "audit.csv")
    cuts = _rows(REPORT / "fei/points.csv")
    points, draws = [], defaultdict(list)
    for seed in image_train.SEEDS:
        (record,) = (r for r in audit if int(r["seed"]) == seed)
        (layer,) = (r for r in layers if r["panel"] == "fei" and int(r["seed"]) == seed)
        extra = root / f"seed-{seed}.npz"
        if (
            image_train.sha(extra) != record["features"]
            or record["checkpoint"] != layer["checkpoint"]
            or image_train.sha(runs / f"quality/layers/fei-{seed}.npz")
            != layer["features"]
        ):
            raise ValueError("FEI feature provenance mismatch")
        z, u = study.features(runs, "fei", seed)
        with np.load(extra, allow_pickle=False) as data:
            ze, ue = _unit(data["z"]), data["u11"].astype(float)
        for method, strength in STRENGTH.items():
            (r,) = (
                r
                for r in cuts
                if r["held"] == "all"
                and r["method"] == method
                and int(r["seed"]) == seed
            )
            model, cut, strict = _frozen(runs, seed, method, z, u, r)
            main = model.encode(z[owners, 0], u[owners, 0], strength)
            expanded = model.encode(ze, ue, strength)
            for label, scores in _scores(main, expanded):
                stats = study.measure(scores, weights, cut, strict)
                draws[label, method].append(stats)
                points.append(
                    {
                        "captures": label,
                        "method": method,
                        "seed": seed,
                        "strength": strength,
                        "cut": cut,
                        "strict": strict,
                        "people": len(owners),
                        **_counts(scores, cut, strict),
                        **dict(zip(study.MEASURES, stats[:, 0], strict=True)),
                    }
                )
        print(seed, "validated and measured", flush=True)
    tables = {
        "audit": audit,
        "brightness": appearance,
        "points": points,
        **_tables(draws),
    }
    out.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=out.parent, prefix=".extra-") as tmp:
        for name, values in tables.items():
            metric_study._save(Path(tmp) / f"{name}.csv", values)
        Path(tmp).rename(out)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--runs", type=Path, default=Path("runs"))
    parser.add_argument("--out", type=Path, default=REPORT / "extra")
    parser.add_argument("--device", type=torch.device, default="mps")
    parser.add_argument(
        "--prepare", action="store_true", help="Extract private features only."
    )
    args = parser.parse_args()
    torch.set_num_threads(2)
    if args.prepare:
        prepare(args.runs, args.device)
    else:
        evaluate(args.runs, args.out)
