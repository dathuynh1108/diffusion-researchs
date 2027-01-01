"""Recover the middle alphabetical MUCT light in the original 276-row coordinate system."""

import argparse
import copy
import csv
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import torch

from . import (
    camera_data,
    camera_extract,
    camera_study,
    image_export,
    image_fit_data,
    image_train,
    metric_encode,
    metric_study,
    pose_fei,
)

_REFERENCE = Path(__file__).resolve().parents[1] / "reports/digiface/camera"


def _sessions(data):
    import cv2
    import onnxruntime as ort

    cv2.setNumThreads(1)
    opts = ort.SessionOptions()
    opts.intra_op_num_threads = opts.inter_op_num_threads = 1
    with pose_fei.verified(data / "buffalo_sc.zip", pose_fei.BUFFALO) as models:
        return tuple(
            ort.InferenceSession(
                models.read(name), opts, providers=["CPUExecutionProvider"]
            )
            for name in ("det_500m.onnx", "w600k_mbf.onnx")
        )


def _baseline(work):
    """Require the published panel, not just mutually consistent local files."""
    for directory, name in (("muct", "metadata.json"), ("a0", "audit.csv")):
        if (work / directory / name).read_bytes() != (
            _REFERENCE / ("a0" if directory == "a0" else "") / name
        ).read_bytes():
            raise ValueError("MUCT provenance differs from the published camera study")
    crops = camera_extract.checked(work / "muct", "crops")
    mobile = camera_extract.checked(work / "muct", "mobile")
    shape = (camera_data.SUBJECTS, 2, len(camera_data.ARCHIVES))
    if crops.shape != (*shape, 112, 112, 3) or crops.dtype != np.uint8:
        raise ValueError("Expected the complete original MUCT camera rows")
    return crops, image_export._checked(mobile, (*shape, 512))


def _positions(keys):
    endpoints = camera_data._positions(keys)
    rows = {owner: row for (owner, _), (row, _) in endpoints.items()}
    middle = {key: rows[key[0]] for key in keys - endpoints.keys()}
    if len(set(middle.values())) != len(middle):
        raise ValueError("Ambiguous middle light")
    return endpoints, middle


def _extract(data, sessions, crops, mobile):
    shape = (camera_data.SUBJECTS, len(camera_data.ARCHIVES))
    images = np.empty((*shape, 112, 112, 3), dtype=np.uint8)
    vectors = np.empty((*shape, 512), dtype=np.float32)
    detected = np.zeros(shape, dtype=bool)
    seen = set()
    keys = None
    with ThreadPoolExecutor(max_workers=4) as pool:
        for col, camera in enumerate(camera_data.ARCHIVES):
            frames = camera_data._read(data, camera)
            if keys is None:
                keys = set(frames)
                endpoints, middle = _positions(keys)
            elif frames.keys() != keys:
                raise ValueError("MUCT camera keys disagree")
            pending = {
                key: pool.submit(camera_data._frame, raw, True, *sessions)
                for key, raw in frames.items()
            }
            for key, future in pending.items():
                digest, score, crop, vector = future.result()
                if digest in seen:
                    raise ValueError("Duplicate decoded MUCT RGB pixels")
                seen.add(digest)
                if key in endpoints:
                    index = (*endpoints[key], col)
                    if not np.array_equal(crop, crops[index]) or not np.array_equal(
                        vector, mobile[index]
                    ):
                        raise ValueError("MUCT endpoint crop or MobileFaceNet mismatch")
                elif score >= pose_fei.MIN_SCORE:
                    row = middle[key]
                    images[row, col], vectors[row, col] = crop, vector
                    detected[row, col] = True
            print(f"Verified MUCT camera {camera}", flush=True)
    # Select only after every endpoint of all 276 people matches its cached row.
    owners = np.flatnonzero(detected.all(axis=1))
    if not len(owners):
        raise ValueError("No complete middle-light rows")
    audit = {
        "source_images": len(seen),
        "duplicate_rgb": 0,
        "endpoint_people": len(crops),
        "endpoint_images_exact": len(endpoints) * shape[1],
        "middle_candidates": len(middle),
        "failed_detections": len(middle) * shape[1] - int(detected.sum()),
        "excluded_incomplete": len(middle) - len(owners),
        "complete_people": len(owners),
        "images": len(owners) * shape[1],
    }
    selected = image_export._checked(vectors[owners], (len(owners), shape[1], 512))
    return owners, images[owners], selected, audit


def _digest(path, array, *, replay=False):
    if replay:
        original = np.load(path, allow_pickle=False)
        if original.dtype != array.dtype or not np.array_equal(original, array):
            raise ValueError("MUCT middle replay mismatch")
    else:
        np.save(path, array, allow_pickle=False)
        path.chmod(0o600)
    return image_train.sha(path)


@torch.inference_mode()
def run(data, original, work, device, *, flip=False):
    """With --flip, replay the existing middle panel and save only reflected A0."""
    out = work / ("middle-flip" if flip else "middle")
    if out.exists():
        raise FileExistsError(out)
    if flip:
        with (work / "middle/audit.csv").open(encoding="utf-8") as file:
            previous = list(csv.DictReader(file))
        if [int(row["seed"]) for row in previous] != list(image_train.SEEDS):
            raise ValueError("Unexpected MUCT middle seeds")
    crops, mobile = _baseline(work)
    owners, middle, vectors, audit = _extract(data, _sessions(data), crops, mobile)
    if flip:
        reflected = np.flip(middle, axis=-2).copy()
    endpoints = crops.reshape(len(crops), -1, 112, 112, 3)
    with TemporaryDirectory(dir=work, prefix=".middle-") as tmp:
        stage = Path(tmp)
        base = work / "middle" if flip else stage
        audit["owners"] = _digest(base / "owners.npy", owners, replay=flip)
        audit["mobile"] = _digest(base / "mobile.npy", vectors, replay=flip)
        rows = []
        for i, seed in enumerate(image_train.SEEDS):
            expected = camera_study._panel("a0", seed, original, work)
            folder = original / "results" / f"seed-{seed}"
            cpu = image_fit_data._encoder(folder, seed, "A0").eval()
            model = copy.deepcopy(cpu).to(device)
            replay = metric_encode._encode(model, endpoints, device)
            if not np.array_equal(replay.reshape(expected.shape), expected):
                raise ValueError("MUCT A0 endpoint replay mismatch")
            z = metric_encode._encode(model, middle, device)
            row = {
                "seed": seed,
                **audit,
                "checked": 8,
                "checkpoint": image_train.sha(folder / "A0/final.pt"),
                "vectors": _digest(base / f"seed-{seed}.npy", z, replay=flip),
            }
            if flip and any(previous[i][k] != str(v) for k, v in row.items()):
                raise ValueError("MUCT middle audit mismatch")
            row.update(metric_encode._check(cpu, middle, z))
            if flip:
                z = metric_encode._encode(model, reflected, device)
                errors = metric_encode._check(cpu, reflected, z)
                row["flipped"] = _digest(stage / f"seed-{seed}-flip.npy", z)
                row["flip_checked"] = 8
                row.update({f"flip_{k}": v for k, v in errors.items()})
            rows.append(row)
            print(seed, len(owners), row["max_l2"], row.get("flip_max_l2"), flush=True)
        metric_study._save(stage / "audit.csv", rows)
        stage.rename(out)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("data", "original", "work"):
        parser.add_argument("--" + key, type=Path, required=True)
    parser.add_argument("--device", type=torch.device, default="mps")
    parser.add_argument(
        "--flip",
        action="store_true",
        help="Replay WORK/middle and write reflected A0 vectors to WORK/middle-flip.",
    )
    torch.set_num_threads(2)
    run(**vars(parser.parse_args()))
