"""Export and check the seed-42 512-D verifier on CPU using validation images."""

import argparse
import csv
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import torch

from ..artifacts import write_json
from ..reviews.teacher_study.analysis.compact_head import CompactHead
from . import image_export, image_fit_data, image_train, metric_export, quality_fresh
from . import image_five_panel as five

MODEL = "arcface-quality512.pt"


def _sample(work: Path, checkpoint_hash: str):
    """Take two views each from eight validation owners spanning the panel."""
    source = work / "fresh-images"
    metadata = json.loads((source / "manifest.json").read_text(encoding="utf-8"))
    splits = metadata.pop("splits")
    if metadata != quality_fresh._manifest():
        raise ValueError("Unexpected validation panel")
    data, record = five._split(
        source, "val", quality_fresh._subjects()["val"], set(), set(), cache=False
    )
    if record != splits["val"]:
        raise ValueError("Validation fingerprint mismatch")
    vectors = work / "fresh" / "seed-42.npz"
    with (vectors.parent / "audit.csv").open(encoding="utf-8") as f:
        (audit,) = (row for row in csv.DictReader(f) if row["seed"] == "42")
    if audit["checkpoint"] != checkpoint_hash or audit["vectors"] != image_train.sha(
        vectors
    ):
        raise ValueError("Validation vectors do not match the audited A0 checkpoint")
    owners = np.linspace(0, five.PER_SPLIT - 1, 8, dtype=int)
    indices = (owners[:, None] * five.VIEWS + np.array([0, five.VIEWS - 1])).ravel()
    inputs = torch.stack([data[int(i)][0] for i in indices])
    with np.load(vectors, allow_pickle=False) as cache:
        shape = (five.PER_SPLIT, five.VIEWS, 512)
        saved = image_export._checked(cache["val"], shape).reshape(-1, 512)[indices]
    return inputs, saved


def _compare(actual, expected, tolerance):
    """Check normalized vectors and all distinct unordered cosine scores."""
    a, b = actual.astype(np.float64), expected.astype(np.float64)
    i, j = np.triu_indices(len(a), 1)

    def cosines(x):
        unit = x / np.linalg.norm(x, axis=1, keepdims=True)
        return (unit @ unit.T)[i, j]

    errors = {
        "max_l2": float(np.linalg.norm(a - b, axis=1).max()),
        "max_cosine_error": float(np.abs(cosines(a) - cosines(b)).max()),
    }
    if not np.isfinite(list(errors.values())).all() or max(errors.values()) > tolerance:
        raise ValueError("Export disagrees with the reference vectors")
    return errors


@torch.inference_mode()
def run(original: Path, work: Path, out: Path):
    if out.exists():
        raise FileExistsError(out)
    base = original / "results" / "seed-42"
    backbone = image_fit_data._encoder(base, 42, "A0").eval()
    checkpoint_hash = image_train.sha(base / "A0" / "final.pt")
    path = work / "models" / "seed-42" / "both.npz"
    head = CompactHead.load(path)
    if head.matrix.shape != (512, 512):
        raise ValueError("Expected the full 512-dimensional projection")
    if np.linalg.matrix_rank(head.matrix) != 512:
        raise ValueError("Expected a full-rank FP32 projection")
    with (work / "models" / "heads.csv").open(encoding="utf-8") as f:
        (fitted,) = (
            row
            for row in csv.DictReader(f)
            if row["seed"] == "42" and row["method"] == "both"
        )
    head_hash = image_train.sha(path)
    if head_hash != fitted["sha256"]:
        raise ValueError("Fitted head digest mismatch")
    x, cached = _sample(work, checkpoint_hash)
    cpu_reference = head.encode(backbone(x).numpy())
    cached_reference = head.encode(cached)
    model = metric_export.Verifier(backbone, head).eval()
    out.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=out.parent, prefix=".quality-export-") as temp:
        stage = Path(temp)
        target = stage / MODEL
        torch.jit.save(torch.jit.script(model), str(target))
        loaded = torch.jit.load(str(target), map_location="cpu").eval()
        shape = (len(x), 512)
        batch = image_export._checked(loaded(x).numpy(), shape)
        one = torch.cat([loaded(row[None]) for row in x]).numpy()
        single = image_export._checked(one, shape)
        audit = {
            "seed": 42,
            "encoder": "A0",
            "head": "both",
            "device": "cpu",
            "split": "fresh/val",
            "images": len(x),
            "pairs": len(x) * (len(x) - 1) // 2,
            "dimension": 512,
            "model_bytes": target.stat().st_size,
            "encoder_sha256": checkpoint_hash,
            "head_sha256": head_hash,
            "model_sha256": image_train.sha(target),
            "vs_cpu_numpy": _compare(batch, cpu_reference, 1e-5),
            "vs_cached_numpy": _compare(batch, cached_reference, 1e-3),
            "single_vs_batch": _compare(single, batch, 1e-5),
        }
        write_json(stage / "audit.json", audit)
        stage.rename(out)
    return audit


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("original", "work", "out"):
        parser.add_argument("--" + key, type=Path, required=True)
    torch.set_num_threads(2)
    print(json.dumps(run(**vars(parser.parse_args())), indent=2))
