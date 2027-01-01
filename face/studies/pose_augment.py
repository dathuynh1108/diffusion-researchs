"""Compare four equal-size training augmentations on fixed MUCT endpoints.

Choose the non-flip alternative by mean validation log-TAR. At check time
use raw one-pass embeddings and keep the validation cut per model fixed.
"""

import argparse
import copy
from pathlib import Path

import numpy as np
import torch
from PIL import Image

from . import (
    camera_extract,
    camera_scores,
    camera_study,
    image_fit_data,
    image_train,
    metric_encode,
    metric_study,
    pose_transfer,
    quality_features,
    quality_muct,
)
from .quality_alignment import _unit

ALTERNATIVES = ("shift", "zoom", "brightness")


def transform(x, method):
    """Input and output are aligned uint8 RGB with shape [owner,10,112,112,3]."""
    if x.ndim != 5 or x.shape[1:] != (10, 112, 112, 3) or x.dtype != np.uint8:
        raise ValueError("Expected the ten aligned RGB images per owner")
    if method == "flip":
        return x[:, :, :, ::-1].copy()
    if method == "shift":
        # Reflect excluding the boundary itself, translating content right by two.
        return np.pad(x, ((0, 0), (0, 0), (0, 0), (2, 0), (0, 0)), mode="reflect")[
            :, :, :, :112
        ].copy()
    if method == "zoom":
        result = np.empty_like(x, order="C")
        for i, frame in enumerate(x.reshape(-1, 112, 112, 3)):
            crop = Image.fromarray(frame[3:109, 3:109])
            result.reshape(-1, 112, 112, 3)[i] = crop.resize(
                (112, 112), Image.Resampling.BILINEAR
            )
        return result
    if method == "brightness":
        return np.rint(x.astype(np.float32) * 0.8).astype(np.uint8)
    raise ValueError("Unknown training augmentation")


@torch.inference_mode()
def _extra(runs, seed, pixels, fit):
    folder = runs / "graph_full/results" / f"seed-{seed}"
    cpu = image_fit_data._encoder(folder, seed, "A0").eval()
    device = torch.device("mps")
    model = copy.deepcopy(cpu).to(device)
    extra, audit = {}, []
    for method in ("flip", *ALTERNATIVES):
        rgb = transform(pixels, method)
        z = metric_encode._encode(model, rgb, device)
        errors = metric_encode._check(cpu, rgb, z)
        replay = ""
        if method == "flip":
            prior = np.load(
                runs / f"quality/muct-flip-{seed}.npy",
                mmap_mode="r",
                allow_pickle=False,
            )
            replay = quality_features._compare(prior[fit], z)["max_l2"]
        extra[method] = z.reshape(len(pixels), 2, 5, 512)
        audit.append(
            {
                "seed": seed,
                "method": method,
                "images": 10 * len(pixels),
                "cpu_checked": 8,
                "flip_replay_l2": replay,
                **errors,
            }
        )
    return extra, audit


def _heads(x, extra):
    """Reuse one-pass WCCN and the same 100-strength augmented fit as flip."""
    models = {}
    for key in ("flip", *ALTERNATIVES):
        for name, model in pose_transfer.heads(x, extra[key], False):
            if name == "wccn" and key == "flip":
                models["wccn"] = model
            if name == "augmented":
                np.testing.assert_array_equal(model.offset, models["wccn"].offset)
                models[key] = model
                break
    return models


def _screen(models, x):
    results = {}
    weights = np.ones((1, len(x)), dtype=int)
    for name, head in models.items():
        scores = camera_scores._scores(head.encode(_unit(x)))
        cut = camera_scores._calibrate(scores, weights)
        metrics = camera_scores._stratum(scores, weights, cut)
        results[name] = {"cut": cut[0], "log_tar": metrics["log_tar"][0]}
    return results


def _select(validation):
    means = {
        key: np.mean([rows[key]["log_tar"] for rows in validation.values()])
        for key in ("wccn", "flip", *ALTERNATIVES)
    }
    return max(ALTERNATIVES, key=means.__getitem__), means


def _check(fitted, validation, choice, weights):
    if choice not in ALTERNATIVES:
        raise ValueError("Expected a non-flip alternative")
    samples = {}
    for key in ("flip", choice):
        runs = []
        for seed, (x, heads) in fitted.items():
            scores = camera_scores._scores(heads[key].encode(_unit(x)))
            cuts = np.full(len(weights), validation[seed][key]["cut"])
            metrics = camera_scores._stratum(scores, weights, cuts)
            runs.append(np.stack([metrics[k] for k in quality_muct.METRICS]))
        samples[key] = np.stack(runs)
    return samples


def run(runs: Path, out: Path):
    if out.exists():
        raise FileExistsError(out)
    work = runs / "multiview"
    dev, check = camera_scores.split(np.arange(276))
    fit, val = dev[:69], dev[69:]
    pixels = camera_extract.checked(work / "muct", "crops")[fit].reshape(
        69, 10, 112, 112, 3
    )
    validation, fitted, audit = {}, {}, []
    for seed in image_train.SEEDS:
        raw = camera_study._panel("a0", seed, runs / "graph_full", work)
        extra, details = _extra(runs, seed, pixels, fit)
        models = _heads(raw[fit], extra)
        audit.extend(details)
        validation[seed] = _screen(models, raw[val])
        fitted[seed] = (raw[check], models)
        print(seed, "validation complete", flush=True)
    choice, means = _select(validation)
    selection = [
        {
            "seed": seed,
            "method": name,
            "selected_alternative": int(choice == name),
            **row,
        }
        for seed, rows in validation.items()
        for name, row in rows.items()
    ]
    selection.extend(
        {
            "seed": "mean",
            "method": name,
            "selected_alternative": int(choice == name),
            "cut": "",
            "log_tar": value,
        }
        for name, value in means.items()
    )
    weights = camera_scores._draws(69, 138, 2000, 7902, 5)[1]
    samples = _check(fitted, validation, choice, weights)
    info = {
        "owners": len(check),
        "genuine": 25 * len(check),
        "impostors": 25 * len(check) * (len(check) - 1),
        "draws": len(weights) - 1,
    }
    rows = [
        {"method": key, **info, **quality_muct._summary(stats.mean(0))}
        for key, stats in samples.items()
    ]
    delta = samples["flip"] - samples[choice]
    effect = {
        "lhs": "flip",
        "rhs": choice,
        **info,
        "positive_seeds": int((delta[:, 0, 0] > 0).sum()),
        **quality_muct._summary(delta.mean(0)),
    }
    out.mkdir(parents=True)
    for filename, items in (
        ("audit", audit),
        ("validation", selection),
        ("scores", rows),
        ("effects", [effect]),
    ):
        metric_study._save(out / f"{filename}.csv", items)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("runs", "out"):
        parser.add_argument("--" + key, type=Path, required=True)
    args = parser.parse_args()
    torch.set_num_threads(2)
    run(args.runs, args.out)
