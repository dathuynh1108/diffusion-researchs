"""Validation-only MobileFaceNet comparisons of fitting views on MUCT endpoints.

Archive all 276 ordered rows. Restrict all metric fits and scores to development
identities. The low-resolution panel is the previously locked synthetic stress.
"""

import argparse
import csv
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from . import (
    camera_extract,
    camera_mobile,
    camera_scores,
    image_train,
    metric_head,
    metric_study,
    pose_augment,
    pose_mobile,
    pose_shared,
    pose_transfer,
    transfer_views,
)
from .quality_alignment import _unit

VIEWS = ("orig", "flip", "zoom")
PANELS = ("clean", "low")
GRID = (0.1, 1, 3, *transfer_views.GRID)


def _read(path):
    with np.load(path, allow_pickle=False) as data:
        if sorted(data.files) != sorted(VIEWS):
            raise ValueError("Unexpected MobileFaceNet views")
        views = {k: data[k] for k in VIEWS}
    for z in views.values():
        if (
            z.shape != (276, 2, 5, 512)
            or z.dtype != np.float32
            or not np.allclose(np.linalg.norm(z, axis=-1), 1, rtol=0, atol=1e-6)
        ):
            raise ValueError("Expected unit FP32 MUCT vectors")
    return views


def _extract(session, crops):
    """Keep the original [owner, first/last light, camera a-e] order for each view."""
    flat = crops.reshape(len(crops), 10, 112, 112, 3)
    views = {}
    maximum = 0.0
    for key in VIEWS:
        rgb = (
            crops
            if key == "orig"
            else pose_augment.transform(flat, key).reshape(crops.shape)
        )
        z = pose_mobile._encode(session, rgb)
        for i in (0, len(crops) // 2, len(crops) - 1):
            for light, cam in ((0, 0), (1, 4)):
                frame = rgb[i, light, cam]
                one = camera_mobile._encode(session, frame[None])[0]
                maximum = max(maximum, float(np.max(np.abs(z[i, light, cam] - one))))
        if maximum > 1e-5:
            raise ValueError("Singleton MobileFaceNet replay failed")
        views[key] = z
        print(key, "verified", flush=True)
    return views, maximum


def cache(runs, data, out):
    import cv2

    root = runs / "quality/mobile-views"
    if root.exists() or (out / "audit.csv").exists():
        raise FileExistsError("MobileFaceNet views already extracted")
    cv2.setNumThreads(1)
    source = runs / "multiview/muct"
    crops = camera_extract.checked(source, "crops")
    if crops.shape != (276, 2, 5, 112, 112, 3) or crops.dtype != np.uint8:
        raise ValueError("Expected aligned MUCT crops")
    session = camera_mobile._session(data / "buffalo_sc.zip")
    root.parent.mkdir(parents=True, exist_ok=True)
    audit = []
    with TemporaryDirectory(dir=root.parent, prefix=".mobile-") as tmp:
        stage = Path(tmp)
        for panel in PANELS:
            pixels = crops if panel == "clean" else pose_mobile._resize(crops, 16)
            views, error = _extract(session, pixels)
            replay = ""
            if panel == "clean":
                reference = camera_extract.checked(source, "mobile")
                replay = pose_mobile._replay(views["orig"], reference)["max_l2"]
            path = stage / f"{panel}.npz"
            np.savez(path, **views)
            path.chmod(0o600)
            saved = _read(path)
            for key in VIEWS:
                np.testing.assert_array_equal(saved[key], views[key])
            audit.append(
                {
                    "panel": panel,
                    "owners": len(crops),
                    "images_per_view": len(crops) * 10,
                    "max_singleton_abs": error,
                    "clean_replay_l2": replay,
                    "sha256": image_train.sha(path),
                }
            )
        stage.rename(root)
    out.mkdir(parents=True, exist_ok=True)
    metric_study._save(out / "audit.csv", audit)


def _models(fit):
    """Use the same original center, trace normalization and grid for each fit."""
    orig, flip, zoom = (_unit(fit[k]) for k in VIEWS)
    if orig.shape != flip.shape or orig.shape != zoom.shape:
        raise ValueError("Expected matched MUCT fit views")
    raw, identity = next(pose_transfer.heads(orig, flip, False))
    yield raw, 0, 0, identity
    center = orig.mean(axis=(0, 1, 2))
    for method, extra in (
        ("wccn", ()),
        ("flip", (flip,)),
        ("zoom", (zoom,)),
        ("balanced", (transfer_views._balanced(flip, zoom),)),
        ("flip_zoom", (flip, zoom)),
    ):
        pooled = np.concatenate((orig, *extra), axis=1).reshape(
            len(orig), -1, orig.shape[-1]
        )
        scatter = metric_head._unit_trace(metric_head._within(pooled))
        for strength in GRID:
            yield (
                method,
                pooled.shape[1],
                strength,
                pose_transfer.head(scatter, center, strength),
            )


def _screen(panel, views):
    fit, dev = pose_shared._development(np.arange(len(views["orig"])))
    training = {k: views[k][fit] for k in VIEWS}
    val = _unit(views["orig"][dev])
    weights = np.ones((1, len(dev)), dtype=np.int64)
    for method, count, strength, head in _models(training):
        scores = camera_scores._scores(head.encode(val))
        cuts = camera_scores._calibrate(scores, weights)
        rates = camera_scores._stratum(scores, weights, cuts)
        yield {
            "panel": panel,
            "method": method,
            "fit_views_per_owner": count,
            "strength": strength,
            "cut": cuts[0],
            "log_tar": rates["log_tar"][0],
            "roc_1000": rates["roc"][0],
        }


def run(runs: Path, out: Path):
    if (out / "validation.csv").exists() or (out / "best.csv").exists():
        raise FileExistsError("Validation results already exist")
    with (out / "audit.csv").open(encoding="utf-8") as f:
        hashes = {row["panel"]: row["sha256"] for row in csv.DictReader(f)}
    rows, best = [], {}
    for panel in PANELS:
        path = runs / "quality/mobile-views" / f"{panel}.npz"
        if hashes[panel] != image_train.sha(path):
            raise ValueError("MobileFaceNet view cache changed")
        for row in _screen(panel, _read(path)):
            rows.append(row)
            key = panel, row["method"]
            if key not in best or row["log_tar"] > best[key]["log_tar"]:
                best[key] = row
    metric_study._save(out / "validation.csv", rows)
    metric_study._save(out / "best.csv", list(best.values()))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--runs", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--cache", action="store_true")
    parser.add_argument("--data", type=Path, default=Path("data/face-pose"))
    args = parser.parse_args()
    if args.cache:
        cache(args.runs, args.data, args.out)
    run(args.runs, args.out)
