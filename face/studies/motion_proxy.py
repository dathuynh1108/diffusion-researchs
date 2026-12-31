"""Calibration of the aligned-crop motion proxy against independent pose labels."""

import argparse
import hashlib
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np

from ..artifacts import write_json
from . import motion_data, pose_data, pose_fei, pose_fei_local, pose_turn
from .connectivity_eval import _write
from .score import read, require

PRIVATE = Path("runs/face-motion-v1/cfp_proxy")


def cfp():
    """Keep only a private, ordered score array for reuse by the CFP controls."""
    info, pairs, _, _ = pose_data.load()
    path = PRIVATE / "geometry.npy"
    meta = PRIVATE / "metadata.json"
    if not PRIVATE.exists():
        images, actual, _ = pose_data.dataset()
        require(np.array_equal(actual, pairs), "CFP ordering mismatch")
        digest = hashlib.sha256(images).hexdigest()
        require(digest == info["ordered_rgb_sha256"], "Changed CFP crops")
        values = motion_data.geometry(images, workers=2)
        PRIVATE.mkdir(parents=True)
        np.save(path, values, allow_pickle=False)
        write_json(
            meta,
            {
                "ordered_rgb_sha256": digest,
                "geometry_sha256": hashlib.sha256(values).hexdigest(),
                "model_sha256": pose_fei.BUFFALO,
                "size": motion_data.SIZE,
                "min_score": motion_data.MIN_SCORE,
                "shape": list(values.shape),
                "dtype": str(values.dtype),
                "order": "pose_data.dataset() unique RGB images",
                "fields": ["top score", "signed nose displacement, positive to image right"],
                "missing": [0, 0],
            },
        )
    details = read(meta)
    scores = np.load(path, allow_pickle=False)
    require(
        details["ordered_rgb_sha256"] == info["ordered_rgb_sha256"]
        and details["geometry_sha256"] == hashlib.sha256(scores).hexdigest()
        and details["model_sha256"] == pose_fei.BUFFALO
        and details["size"] == motion_data.SIZE
        and details["min_score"] == motion_data.MIN_SCORE
        and scores.shape == (6877, 2)
        and scores.dtype == np.float32
        and np.isfinite(scores).all(),
        "Invalid CFP proxy cache",
    )
    return scores, pairs


def fei():
    """Replay just the ten rotation views and verify their original alignment scores."""
    import cv2
    import onnxruntime as ort

    cv2.setNumThreads(1)
    opts = ort.SessionOptions()
    opts.intra_op_num_threads = opts.inter_op_num_threads = 1
    with pose_fei.verified(pose_data.MODEL, pose_fei.BUFFALO) as models:
        net = ort.InferenceSession(
            models.read("det_500m.onnx"), opts, providers=["CPUExecutionProvider"]
        )
    original = np.load(pose_fei.OUTPUT / "geometry.npy", allow_pickle=False)
    require(hashlib.sha256(original).hexdigest() == pose_fei_local.GEOMETRY, "Changed FEI cache")
    images = np.empty((200, 10, 112, 112, 3), dtype=np.uint8)
    seen = set()
    with ThreadPoolExecutor(2) as pool:
        for i, digest in enumerate(pose_fei.ARCHIVES, 1):
            path = pose_fei.ROOT / "fei" / f"originalimages_part{i}.zip"
            with pose_fei.verified(path, digest) as z:
                work = []
                for name in z.namelist():
                    key = pose_fei.position(name)
                    if key[1] < 10:
                        work.append((key, pool.submit(pose_fei.aligned_crop, z.read(name), net)))
                for key, future in work:
                    _, image, score = future.result()
                    require(key not in seen and image is not None, "Bad FEI position")
                    require(np.array_equal(np.float32(score), original[key]), "Different landmarks")
                    images[key] = image
                    seen.add(key)
    require(len(seen) == 2000, "Missing FEI rotation views")
    return motion_data.geometry(images, workers=2)


def ranks(array):
    """Zero-based midranks including ties."""
    _, index, counts = np.unique(array, return_inverse=True, return_counts=True)
    return (np.cumsum(counts) - (counts + 1) / 2)[index]


def spearman(x, y):
    if len(np.unique(x)) < 2 or len(np.unique(y)) < 2:
        return None
    return float(np.corrcoef(ranks(x), ranks(y))[0, 1])


def detection(name, group, values):
    valid = values[..., 0] >= motion_data.MIN_SCORE
    x = values[..., 1][valid]
    return {
        "dataset": name,
        "group": group,
        "images": valid.size,
        "usable": len(x),
        "yield": float(valid.mean()),
        "median_signed": float(np.median(x)) if len(x) else "",
        **{
            f"absolute_p{p}": float(np.percentile(abs(x), p)) if len(x) else ""
            for p in (10, 50, 90)
        },
    }


def series(name, group, values, order, orientation):
    """One rank correlation per trajectory. Pool sign hits over accepted nonzero roles."""
    mask = values[..., 0] >= motion_data.MIN_SCORE
    observed = values[..., 1]
    signed = mask & (order != 0)
    confident_side = signed & (abs(observed) >= 0.05)
    correct = orientation * observed * order > 0
    rho, magnitude = [], []
    for valid, row in zip(mask, observed, strict=True):
        direct = spearman(order[valid], row[valid])
        absolute = spearman(abs(order[valid]), abs(row[valid]))
        if direct is not None:
            rho.append(direct)
        if absolute is not None:
            magnitude.append(absolute)
    adjacent = mask[:, :-1] & mask[:, 1:]
    increasing = orientation * np.diff(observed, axis=1) > 0
    return {
        "dataset": name,
        "group": group,
        "trajectories": len(values),
        "complete": int(mask.all(axis=1).sum()),
        "signed_rhos": len(rho),
        "signed_mean": float(np.mean(rho)) if rho else "",
        "signed_median": float(np.median(rho)) if rho else "",
        "magnitude_rhos": len(magnitude),
        "magnitude_median": float(np.median(magnitude)) if magnitude else "",
        "orientation": orientation,
        "side_total": int((order != 0).sum() * len(values)),
        "side_usable": int(signed.sum()),
        "side_correct": int((signed & correct).sum()),
        "side_usable_005": int(confident_side.sum()),
        "side_correct_005": int((confident_side & correct).sum()),
        "adjacent_usable": int(adjacent.sum()),
        "adjacent_correct": int((adjacent & increasing).sum()),
    }


def separation(scores, pairs):
    front = np.union1d(pairs[0], pairs[1, :, :, 0])
    profile = np.unique(pairs[1, :, :, 1])
    require(not np.intersect1d(front, profile).size, "Overlapping view roles")
    require(len(front) + len(profile) == len(scores), "Incomplete CFP roles")
    rows = [
        detection("CFP", k, scores[idx]) for k, idx in (("frontal", front), ("profile", profile))
    ]
    good = scores[:, 0] >= motion_data.MIN_SCORE
    f = np.sort(abs(scores[front[good[front]], 1]))
    p = abs(scores[profile[good[profile]], 1])
    require(len(f) and len(p), "Empty usable role")
    wins = np.searchsorted(f, p, side="left")
    ties = np.searchsorted(f, p, side="right") - wins
    auc = float((wins + ties / 2).mean() / len(f))
    cuts = [
        {
            "threshold": t,
            "frontal_usable": len(f),
            "frontal_above_or_equal": int((f >= t).sum()),
            "profile_usable": len(p),
            "profile_above_or_equal": int((p >= t).sum()),
            "usable_auc": auc,
        }
        for t in (0.05, 0.1, 0.2, 0.3, 0.4, 0.5)
    ]
    return rows, cuts


def run(output):
    if output.exists():
        raise FileExistsError(output)
    rows, thresholds = separation(*cfp())
    poses = motion_data.geometry(pose_turn.crops(), workers=2).reshape(15, 2, 13, 2)
    pan = np.arange(-90, 91, 15)
    trends = [series("Pointing04", str(i + 1), poses[:, i], pan, -1) for i in (0, 1)]
    trends.append(series("Pointing04", "all", poses.reshape(30, 13, 2), pan, -1))
    rows.append(detection("Pointing04", "all", poses))
    rows.extend(detection("Pointing04", a, poses[:, :, j]) for j, a in enumerate(pan))
    print("Checked CFP and Pointing'04", flush=True)
    rotation = fei()
    trends.append(series("FEI", "all", rotation, np.arange(1, 11) - 5.5, 1))
    rows.append(detection("FEI", "all", rotation))
    rows.extend(detection("FEI", j + 1, rotation[:, j]) for j in range(10))
    output.mkdir(parents=True)
    _write(output / "detection.csv", rows)
    _write(output / "series.csv", trends)
    _write(output / "separation.csv", thresholds)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=Path("face/reviews/motion/proxy"))
    run(**vars(parser.parse_args()))
