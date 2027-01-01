"""Export frozen A0 and its one-pass MUCT projection, replaying calibration only."""

import argparse
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import torch

from ..artifacts import write_json
from ..reviews.teacher_study.analysis.compact_head import CompactHead
from . import (
    camera_extract,
    camera_scores,
    image_export,
    image_fit_data,
    image_train,
    metric_export,
    pose_transfer,
    quality_export,
)
from .image_batches import _normalize
from .quality_alignment import _unit

MODEL = "arcface-512.pt"


def _calibration(runs, path):
    (raw, flip), fit, cal, *_ = pose_transfer.inputs(runs, 42)
    if len(fit) != 69 or len(cal) != 69 or len(np.unique(np.r_[fit, cal])) != 138:
        raise ValueError("Expected 69 fit and 69 disjoint calibration people")
    fitted = dict(pose_transfer.heads(raw[fit], flip[fit], both=False))["augmented"]
    head = CompactHead.load(path)
    if not np.array_equal(head.offset, fitted.offset) or not np.array_equal(
        head.matrix, fitted.matrix
    ):
        raise ValueError("Stored one-pass head differs from the training-only refit")
    if head.matrix.shape != (512, 512) or np.linalg.matrix_rank(head.matrix) != 512:
        raise ValueError("Expected a full-rank 512-D projection")
    crops = camera_extract.checked(runs / "multiview/muct", "crops")
    if crops.shape != (len(raw), 2, 5, 112, 112, 3) or crops.dtype != np.uint8:
        raise ValueError("Expected two lighting sets of five aligned RGB crops")
    images = crops[cal].reshape(-1, 112, 112, 3)
    # pose_parity.head_inputs(..., both=False) uses the original direction alone.
    cached = head.encode(_unit(raw[cal])).reshape(-1, 512)
    return head, _normalize(torch.from_numpy(images)).contiguous(), cached


def _replay(cached, numpy_cpu, scripted):
    """Compare scores and decisions with and without recalibrating the CPU cut."""

    def scores(x):
        return camera_scores._scores(x.reshape(-1, 2, 5, 512))

    reference = scores(cached)
    n = len(reference)
    weights = np.ones((1, n), dtype=np.int64)
    cut = float(camera_scores._calibrate(reference, weights)[0])
    genuine = np.eye(n, dtype=bool)

    def compare(x):
        actual = scores(x)
        cpu_cut = float(camera_scores._calibrate(actual, weights)[0])
        changed = (actual > cut) != (reference > cut)
        return {
            "max_score_error": float(np.abs(actual - reference).max()),
            "recalibrated_cut": cpu_cut,
            "cut_delta": cpu_cut - cut,
            "changed_genuine_at_mps_cut": int(changed[genuine].sum()),
            "changed_impostors_at_mps_cut": int(changed[~genuine].sum()),
            "changed_after_recalibration": int(
                ((actual > cpu_cut) != (reference > cut)).sum()
            ),
        }

    return {
        "people": n,
        "genuine": n * 25,
        "impostors": n * (n - 1) * 25,
        "fmr_target": 0.001,
        "rule": "cosine > cut",
        "mps_cut": cut,
        "cpu_numpy": compare(numpy_cpu),
        "torchscript_single": compare(scripted),
    }


def _infer(model, x, batch_size):
    values = torch.cat([model(batch) for batch in x.split(batch_size)]).numpy()
    return image_export._checked(values, (len(x), 512))


@torch.inference_mode()
def run(runs: Path, out: Path):
    if out.exists():
        raise FileExistsError(out)
    source = runs / "graph_full/results/seed-42"
    backbone = image_fit_data._encoder(source, 42, "A0").eval()
    path = runs / "quality/pose-models/one-42.npz"
    head, x, cached = _calibration(runs, path)
    # CPU convolutions may use different kernels for batches and individual
    # images. Isolate the projection check by matching the batch size exactly.
    numpy_cpu = head.encode(_unit(_infer(backbone, x, 1)))
    numpy_batch = head.encode(_unit(_infer(backbone, x, 32)))
    verifier = metric_export.Verifier(backbone, head).eval()
    out.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=out.parent, prefix=".pose-export-") as temp:
        stage = Path(temp)
        model = stage / MODEL
        torch.jit.save(torch.jit.script(verifier), str(model))
        loaded = torch.jit.load(str(model), map_location="cpu").eval()
        batch = _infer(loaded, x, 32)
        single = _infer(loaded, x, 1)
        audit = {
            "seed": 42,
            "encoder": "A0",
            "epoch": 77,
            "head": "one/augmented",
            "head_refit_exact": True,
            "fit_people": 69,
            "input": "aligned RGB FP32 [N,3,112,112], (pixel-127.5)/127.5",
            "dimension": 512,
            "unit_output": True,
            "flip_inference": False,
            "threshold_embedded": False,
            "device": "cpu",
            "split": "MUCT endpoint calibration",
            "images": len(x),
            "unordered_pairs": len(x) * (len(x) - 1) // 2,
            "model_bytes": model.stat().st_size,
            "encoder_sha256": image_train.sha(source / "A0/final.pt"),
            "head_sha256": image_train.sha(path),
            "model_sha256": image_train.sha(model),
            "single_vs_cpu_numpy": quality_export._compare(single, numpy_cpu, 1e-5),
            "batch32_vs_cpu_numpy": quality_export._compare(batch, numpy_batch, 1e-5),
            "single_vs_mps_numpy": quality_export._compare(single, cached, 1e-3),
            "single_vs_batch32": quality_export._compare(single, batch, 1e-3),
            "calibration": _replay(cached, numpy_cpu, single),
        }
        write_json(stage / "audit.json", audit)
        stage.rename(out)
    return audit


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("runs", "out"):
        parser.add_argument("--" + key, type=Path, required=True)
    torch.set_num_threads(2)
    print(json.dumps(run(**vars(parser.parse_args())), indent=2))
