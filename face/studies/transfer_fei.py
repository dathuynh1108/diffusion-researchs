"""Prepare local research-only FEI features. Never redistribute archives or caches.

Use the four official ZIPs in data/face-pose/fei and buffalo_sc.zip alongside
that folder, as in pose_fei. No raw images are written by this program.
"""

import argparse
import copy
import hashlib
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import torch
from PIL import __version__ as pillow_version

from ..artifacts import write_json
from . import (
    image_export,
    image_fit_data,
    image_train,
    metric_encode,
    metric_study,
    pose_augment,
    pose_fei,
    pose_fei_local,
    pose_middle,
)

_REFERENCE = Path(__file__).resolve().parents[1] / "reviews/manifold"


def _panel(valid, mask):
    """Invalid detections keep their original slot and contain an exact zero."""
    image_export._checked(valid, (int(mask.sum()), 512))
    z = np.zeros((*mask.shape, 512), dtype=np.float32)
    z[mask] = valid
    return z


def _views(crops, mask):
    # pose_augment.transform operates independently per image but expects
    # groups of ten. Restore the original FEI ordering before applying the mask.
    grouped = crops.reshape(-1, 10, 112, 112, 3)
    arrays = {"orig": crops[mask, None]}
    for key in ("flip", "zoom"):
        images = pose_augment.transform(grouped, key).reshape(crops.shape)
        arrays[key] = images[mask, None]
    return arrays


def _mobile(session, images):
    # Mirror pose_fei.encode's singleton inference and 1-D norm exactly.
    vectors = np.empty((len(images), 512), dtype=np.float32)
    for i, crop in enumerate(images):
        x = (crop.astype(np.float32) - 127.5) / 127.5
        z = session.run(None, {"input.1": x.transpose(2, 0, 1)[None]})[0][0]
        norm = np.linalg.norm(z)
        if z.shape != (512,) or not np.isfinite(norm) or norm < 1e-8:
            raise ValueError("Invalid MobileFaceNet vector")
        vectors[i] = z / norm
    return vectors


def _reference(panel):
    return json.loads(
        (_REFERENCE / panel / "extraction.json").read_text(encoding="utf-8")
    )


def _inputs():
    import cv2
    import onnxruntime as ort

    detector, recognizer = pose_middle._sessions(pose_fei.ROOT)
    # Checks all four archive hashes, member positions, decoded RGB uniqueness
    # and the ordered digest of all 2,800 original images.
    crops, scores = pose_fei_local.replay(detector)
    mask = scores[:, :, 0] >= pose_fei.MIN_SCORE
    prior = _reference("paths")
    counts = [prior["views"][str(i + 1)]["accepted"] for i in range(14)]
    if (
        mask.shape != (200, 14)
        or not np.array_equal(mask.sum(axis=0), counts)
        or int(mask.all(axis=1).sum()) != prior["complete_people"]
        or not np.array_equal(crops.any(axis=(2, 3, 4)), mask)
    ):
        raise ValueError("FEI coverage differs from the original detector run")
    images = crops[mask]
    geometry = hashlib.sha256(scores).hexdigest()
    aligned = hashlib.sha256(images).hexdigest()
    mobile = _panel(_mobile(recognizer, images), mask)
    metadata = {
        "source": "https://fei.edu.br/~cet/facedatabase.html",
        "archive_sha256": pose_fei.ARCHIVES,
        "buffalo_sc_sha256": pose_fei.BUFFALO,
        "ordered_rgb_hashes_sha256": pose_fei_local.RGB,
        "geometry_sha256": geometry,
        "valid_crop_sha256": aligned,
        "prior_geometry_exact": geometry == prior["geometry_sha256"],
        "prior_crops_exact": aligned == _reference("paths_local")["valid_crop_sha256"],
        "prior_mobile_exact": hashlib.sha256(mobile).hexdigest() == prior["sha256"],
        "threshold": pose_fei.MIN_SCORE,
        "order": "Numeric subject and view, zero-based arrays",
        "shape": list(mobile.shape),
        "accepted": int(mask.sum()),
        "failed": int((~mask).sum()),
        "complete_people": int(mask.all(axis=1).sum()),
        "accepted_per_view": counts,
        "missing": "mask=False and zero vector for every encoder and variant",
        "variants": ["orig", "flip", "zoom"],
        "versions": {
            "opencv": cv2.__version__,
            "onnxruntime": ort.__version__,
            "pillow": pillow_version,
            "numpy": np.__version__,
            "torch": str(torch.__version__),
        },
    }
    print(
        "FEI accepted",
        metadata["accepted"],
        "complete",
        metadata["complete_people"],
        flush=True,
    )
    return _views(crops, mask), mask, mobile, metadata


def _seed(original, seed, device, views, mask, stage):
    source = original / "results" / f"seed-{seed}"
    cpu = image_fit_data._encoder(source, seed, "A0").eval()
    model = copy.deepcopy(cpu).to(device)
    arrays, errors = {}, {}
    for name, images in views.items():
        encoded = metric_encode._encode(model, images, device)
        for key, value in metric_encode._check(cpu, images, encoded).items():
            errors[key] = max(errors.get(key, 0), value)
        arrays[name] = _panel(encoded[:, 0], mask)
    path = stage / f"seed-{seed}.npz"
    np.savez(path, **arrays)
    path.chmod(0o600)
    return {
        "seed": seed,
        "checkpoint": image_train.sha(source / "A0/final.pt"),
        "vectors": image_train.sha(path),
        "images_per_variant": int(mask.sum()),
        "cpu_checked": 8 * len(arrays),
        **errors,
    }


@torch.inference_mode()
def run(original, out, device):
    if out.exists():
        raise FileExistsError(out)
    views, mask, mobile, metadata = _inputs()
    metadata["device"] = str(device)
    out.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=out.parent, prefix=".fei-") as tmp:
        stage = Path(tmp)
        for name, data in (("mobile", mobile), ("mask", mask)):
            path = stage / f"{name}.npy"
            np.save(path, data, allow_pickle=False)
            path.chmod(0o600)
            metadata[f"{name}_sha256"] = image_train.sha(path)
        rows = []
        for seed in image_train.SEEDS:
            row = _seed(original, seed, device, views, mask, stage)
            rows.append(row)
            print(seed, "max_cpu_l2", row["max_l2"], flush=True)
        metric_study._save(stage / "audit.csv", rows)
        write_json(stage / "metadata.json", metadata)
        stage.rename(out)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("original", "out"):
        parser.add_argument("--" + key, type=Path, required=True)
    parser.add_argument("--device", type=torch.device, default="mps")
    torch.set_num_threads(2)
    run(**vars(parser.parse_args()))
