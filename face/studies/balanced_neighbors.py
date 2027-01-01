"""Compare soft weighting with a neighborhood size selected on part-5 validation."""

import argparse
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from ..reviews.teacher_study.analysis.compact_head import CompactHead
from . import balanced_scores as bs
from . import (
    balanced_study,
    camera_controls,
    image_train,
    image_verify,
    metric_head,
    metric_study,
)

SIZES = (1, 3, 7, 15, 31)


def candidates(x, pca):
    d = len(pca.offset)
    if x.shape[1:] != (32, d) or not np.allclose(
        np.linalg.norm(x, axis=2), 1, atol=1e-6, rtol=0
    ):
        raise ValueError("Expected 32 unit training images per person")
    w = np.zeros((d, d))
    moments = {k: np.zeros_like(w) for k in SIZES}
    for start in range(0, len(x), 64):
        z = x[start : start + 64].astype(float)
        z /= np.linalg.norm(z, axis=2, keepdims=True)
        w += metric_head._within(z)
        for k, scatter in moments.items():
            scatter += metric_head._within(camera_controls._knn(z, k) @ z)
    w = metric_head._unit_trace(w)
    return {
        k: metric_head._head(
            pca.matrix.astype(float),
            (2 * w + metric_head._unit_trace(s)) / 3,
            pca.offset,
        )
        for k, s in moments.items()
    }


def _load(work, seed, name):
    return CompactHead.load(work / "score-a0" / f"{seed}-{name}.npz")


def _select(scores):
    return max(SIZES, key=lambda k: np.mean(scores[k]))


def _validate(original, work, weights, stage):
    scores = {k: [] for k in SIZES}
    rows = []
    for seed in image_train.SEEDS:
        with np.load(work / "part5" / f"seed-{seed}.npz", allow_pickle=False) as f:
            val = f["val"]
        x = np.load(original / "fit" / f"seed-{seed}.npy", allow_pickle=False)
        heads = candidates(x, _load(work, seed, "pca"))
        for k, reference in ((7, "knn"), (31, "wccn")):
            ref = _load(work, seed, reference)
            if not np.allclose(heads[k].matrix, ref.matrix, rtol=0, atol=1e-6):
                raise ValueError("Local-mean control mismatch")
        for k, head in heads.items():
            head.save(stage / f"{seed}-{k}.npz")
            result = bs.measure(head.encode(val), weights[:1])
            score = bs.mix(result["log"], bs.CROSS_FRACTION)[0]
            scores[k].append(score)
            rows.append({"seed": seed, "k": k, "log_tar": score})
    choice = _select(scores)
    metric_study._save(
        stage / "validation.csv",
        [{**r, "selected": int(r["k"] == choice)} for r in rows],
    )
    print("Selected k on validation:", choice, flush=True)
    return choice


def run(original, work, out):
    if out.exists():
        raise FileExistsError(out)
    out.parent.mkdir(parents=True, exist_ok=True)
    v, t = image_verify._draws(1000, 1000, 2000, 7847, 8)
    records = {split: {"tar": {}, "log": {}} for split in ("val", "test")}
    points = []
    with TemporaryDirectory(dir=out.parent, prefix=".neighbors-") as tmp:
        stage = Path(tmp)
        k = _validate(original, work, v, stage)
        for seed in image_train.SEEDS:
            arrays = balanced_study._panel(original, work, seed, "part5")
            heads = {
                "graph": _load(work, seed, "graph"),
                "wccn": _load(work, seed, "wccn"),
                f"knn{k}": CompactHead.load(stage / f"{seed}-{k}.npz"),
            }
            for method, head in heads.items():
                val, test = (head.encode(x) for x in arrays)
                calibration = bs.measure(val, v)
                check = bs.measure(test, t, calibration["threshold"])
                for name, result in (("val", calibration), ("test", check)):
                    for metric, mapping in records[name].items():
                        mapping.setdefault(method, []).append(result[metric])
                    points.append(balanced_study._point(seed, method, name, result))
                print(seed, method, points[-1]["log_all"], flush=True)
        metric_study._save(stage / "points.csv", points)
        balanced_study._summary(stage, records)
        stage.rename(out)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("original", "work", "out"):
        parser.add_argument("--" + key, type=Path, required=True)
    run(**vars(parser.parse_args()))
