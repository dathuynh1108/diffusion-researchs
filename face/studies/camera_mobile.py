"""Encode aligned DigiFace training RGB in the same order as image_fit_data."""

import argparse
import hashlib
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from ..data import SIZE, _Folder
from . import image_fit_data, pose_fei
from .prepare_eval import PILOT_FINGERPRINTS


def _session(model: Path):
    import onnxruntime as ort

    options = ort.SessionOptions()
    options.intra_op_num_threads = 2
    options.inter_op_num_threads = 1
    # w600k_mbf has dynamic inputs but declares [1, 512] for every output.
    # Check actual batch shapes and replay singletons instead of logging per batch.
    options.log_severity_level = 3
    with pose_fei.verified(model, pose_fei.BUFFALO) as archive:
        return ort.InferenceSession(
            archive.read("w600k_mbf.onnx"), options, providers=["CPUExecutionProvider"]
        )


def _encode(session, rgb: np.ndarray) -> np.ndarray:
    if rgb.dtype != np.uint8 or rgb.shape[1:] != (SIZE, SIZE, 3):
        raise ValueError("Expected aligned RGB uint8 images")
    x = np.ascontiguousarray(rgb.transpose(0, 3, 1, 2), dtype=np.float32)
    x -= 127.5
    x /= 127.5
    (vectors,) = session.run(None, {"input.1": x})
    if vectors.dtype != np.float32 or vectors.shape != (len(rgb), 512):
        raise ValueError("Expected one float32 MobileFaceNet embedding per image")
    norms = np.linalg.norm(vectors, axis=1, keepdims=True)
    if not np.isfinite(norms).all() or (norms < 1e-8).any():
        raise ValueError("Invalid MobileFaceNet embedding norm")
    return vectors / norms


def _extract(session, train: _Folder) -> tuple[np.ndarray, float]:
    rows = image_fit_data._rows(train)
    ordered = rows.ravel()
    z = np.empty((len(ordered), 512), dtype=np.float32)
    replay_error = 0.0
    for start in range(0, len(ordered), 8):
        indices = ordered[start : start + 8]
        rgb = np.stack([train._pixels(i) for i in indices])
        batch = _encode(session, rgb)
        if start in (0, len(ordered) // 2, len(ordered) - 8):
            for i in (0, 3, 7):
                single = _encode(session, rgb[i : i + 1])[0]
                delta = float(np.max(np.abs(single - batch[i])))
                if delta > 1e-5:
                    raise ValueError("Singleton and batched embeddings differ")
                replay_error = max(replay_error, delta)
        z[start : start + len(indices)] = batch
    if not np.allclose(np.linalg.norm(z, axis=1), 1, rtol=0, atol=1e-6):
        raise ValueError("Expected unit MobileFaceNet embeddings")
    return z.reshape(*rows.shape, 512), replay_error


def run(data: Path, model: Path, out: Path) -> None:
    if out.exists():
        raise FileExistsError("MobileFaceNet training array already exists")
    session = _session(model)
    # The fingerprint includes the training flip setting. _pixels reads unflipped RGB.
    train = _Folder(data / "train", 0, True, False, set(), set(), cache_rgb=True)
    if train.fingerprint != PILOT_FINGERPRINTS["train"]:
        raise ValueError("Training data fingerprint mismatch")
    print(f"Verified model and {len(train)} aligned training images.", flush=True)
    z, replay_error = _extract(session, train)
    out.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=out.parent, prefix=".mobile-") as tmp:
        staged = Path(tmp) / "vectors.npy"
        np.save(staged, z, allow_pickle=False)
        out.hardlink_to(staged)
    print(f"shape={z.shape} dtype={z.dtype} replay_max_abs={replay_error:.8g}")
    print(f"vectors_sha256={hashlib.sha256(z).hexdigest()}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("data", "model", "out"):
        parser.add_argument("--" + name, type=Path, required=True)
    args = parser.parse_args()
    run(args.data, args.model, args.out)


if __name__ == "__main__":
    main()
