"""Synthetic resolution stress on aligned MUCT with one MobileFaceNet pass per photo.

Choose resolution from raw development ROC only. Fit reflections are training
augmentation. Paired intervals condition on the fit and development thresholds.
"""

import argparse
from pathlib import Path

import numpy as np

from . import (
    camera_extract,
    camera_mobile,
    camera_scores,
    metric_study,
    pose_fei,
    pose_transfer,
    quality_muct,
)
from .quality_alignment import _unit

RESOLUTIONS = (12, 16, 24, 32)
TARGET = 0.60


def _resize(crops, side):
    import cv2

    out = np.empty_like(crops)
    for src, dst in zip(
        crops.reshape(-1, 112, 112, 3), out.reshape(-1, 112, 112, 3), strict=True
    ):
        small = cv2.resize(src, (side, side), interpolation=cv2.INTER_AREA)
        dst[:] = cv2.resize(small, (112, 112), interpolation=cv2.INTER_LINEAR)
    return out


def _encode(session, crops):
    rgb = crops.reshape(-1, 112, 112, 3)
    batches = [
        camera_mobile._encode(session, rgb[i : i + 16]) for i in range(0, len(rgb), 16)
    ]
    return np.concatenate(batches).reshape(*crops.shape[:3], 512)


def _select(session, dev):
    """Retain selected dev embeddings for calibration without another forward pass."""
    screen = []
    candidates = {}
    for side in RESOLUTIONS:
        x = _encode(session, _resize(dev, side))
        candidates[side] = x
        scores = camera_scores._scores(x)
        weights = np.ones((1, len(x)), dtype=np.int64)
        raw = camera_scores._stratum(scores, weights, np.ones(1))["log_tar"][0]
        screen.append({"resolution": side, "dev_owners": len(x), "raw_log_tar": raw})
    size = min(screen, key=lambda row: abs(row["raw_log_tar"] - TARGET))["resolution"]
    for row in screen:
        row["selected"] = int(row["resolution"] == size)
    return size, candidates[size], screen


def _replay(clean, reference):
    if clean.shape != reference.shape or not np.allclose(
        clean, reference, rtol=0, atol=1e-5
    ):
        raise ValueError("Clean MobileFaceNet replay failed")
    delta = clean.astype(float) - reference
    return {
        "images": clean.size // 512,
        "max_abs": np.abs(delta).max(),
        "max_l2": np.linalg.norm(delta, axis=-1).max(),
    }


def _evaluate(side, train, reflected, dev, check, weights):
    samples, rows = {}, []
    dev, check = _unit(dev), _unit(check)
    calibration = np.ones((1, len(dev)), np.int64)
    info = {
        "condition": "clean" if side == 112 else "synthetic_resize",
        "resolution": side,
        "fit_owners": len(train),
        "dev_owners": len(dev),
        "check_owners": len(check),
        "draws": len(weights) - 1,
    }
    for name, model in pose_transfer.heads(train, reflected, False):
        if name not in ("raw", "wccn", "augmented"):
            continue
        scores = camera_scores._scores(model.encode(dev))
        cut = camera_scores._calibrate(scores, calibration)[0]
        point, draws = pose_transfer.evaluate(
            camera_scores._scores(model.encode(check)), weights, cut
        )
        rows.append(
            {
                **info,
                "method": name,
                "cut": cut,
                **point,
                **quality_muct._summary(draws),
            }
        )
        samples[name] = draws
    diff = samples["augmented"] - samples["wccn"]
    effect = {**info, "lhs": "augmented", "rhs": "wccn", **quality_muct._summary(diff)}
    return rows, effect


def run(runs: Path, data: Path, out: Path):
    if out.exists():
        raise FileExistsError(out)
    import cv2
    import onnxruntime as ort

    cv2.setNumThreads(1)
    root = runs / "multiview/muct"
    crops = camera_extract.checked(root, "crops")
    if crops.dtype != np.uint8 or crops.shape != (276, 2, 5, 112, 112, 3):
        raise ValueError("Unexpected MUCT crops")
    development, check = camera_scores.split(np.arange(len(crops)))
    fit, dev = development[:69], development[69:]
    session = camera_mobile._session(data / "buffalo_sc.zip")
    size, selected, screen = _select(session, crops[dev])
    print(f"Locked synthetic resolution {size}", flush=True)
    clean = _encode(session, crops)
    replay = _replay(clean, camera_extract.checked(root, "mobile"))
    replay.update(
        {
            "buffalo_sc_sha256": pose_fei.BUFFALO,
            "opencv": cv2.__version__,
            "onnxruntime": ort.__version__,
        }
    )
    weights = camera_scores._draws(69, 138, 2000, 7902, 5)[1]
    scores, effects = [], []
    for side in (112, size):
        if side == 112:
            pixels = crops[fit]
            train, val, test = clean[fit], clean[dev], clean[check]
        else:
            pixels = _resize(crops[fit], side)
            train = _encode(session, pixels)
            val = selected
            test = _encode(session, _resize(crops[check], side))
        reflected = _encode(session, np.flip(pixels, axis=-2))
        rows, effect = _evaluate(side, train, reflected, val, test, weights)
        scores.extend(rows)
        effects.append(effect)
    out.mkdir(parents=True)
    for key, rows in (
        ("validation", screen),
        ("scores", scores),
        ("effects", effects),
        ("audit", [replay]),
    ):
        metric_study._save(out / f"{key}.csv", rows)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("runs", "data", "out"):
        parser.add_argument("--" + name, type=Path, required=True)
    run(**vars(parser.parse_args()))
