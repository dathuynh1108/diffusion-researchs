"""Replay the original FEI detector on CPU and encode identical crops with frozen A0."""

import hashlib
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import torch

from ..artifacts import inference_model, write_json
from . import pose_fei as fei
from .connectivity_data import CHECKPOINT_SHA256
from .pose_data import ROOT, encode, local_models
from .positive_eval import _digest
from .score import TRAINING, checked_snapshot, read, require

OUTPUT = ROOT / "fei_local"
GEOMETRY = "6dcfc05e77822914fc1d7bedcad135466753ceae87856b7a70d10750ab566616"
RGB = "6014e13ef7a72dc5c894efb8b8d0606b75c6e1141629d91e1c08f7390ca9ba48"


def frozen_model():
    _, path, arm, seed = next(item for item in local_models() if item[0] == "A0_frozen")
    run = read(path.with_name("run.json"))
    require(
        run["fingerprints"] == TRAINING
        and run["config"]["experiment"] == arm == "A0"
        and run["config"]["seed"] == seed == 43
        and _digest(path) == CHECKPOINT_SHA256,
        "Unexpected FEI encoder",
    )
    return inference_model(checked_snapshot(path, run, 77)).to("cuda").eval()


def replay(detector):
    scores = np.zeros((200, 14, 2), dtype=np.float32)
    crops = np.zeros((200, 14, 112, 112, 3), dtype=np.uint8)
    pixels = {}
    with ThreadPoolExecutor(6) as workers:
        for i, digest in enumerate(fei.ARCHIVES, 1):
            path = fei.ROOT / "fei" / f"originalimages_part{i}.zip"
            with fei.verified(path, digest) as source:
                pending = [
                    (
                        fei.position(entry.filename),
                        workers.submit(fei.aligned_crop, source.read(entry), detector),
                    )
                    for entry in source.infolist()
                ]
                for key, future in pending:
                    require(key not in pixels, "Duplicate FEI position")
                    pixels[key], crop, scores[key] = future.result()
                    if crop is not None:
                        crops[key] = crop
            print(f"Replayed {len(pixels)} / 2800 FEI views", flush=True)
    require(len(pixels) == len(set(pixels.values())) == 2800, "Bad FEI inventory")
    digest = hashlib.sha256(b"".join(pixels[k] for k in sorted(pixels))).hexdigest()
    require(digest == RGB, "FEI input order changed")
    return crops, scores


def verify_geometry(scores, reference, expected):
    require(
        scores.shape == reference.shape == (200, 14, 2)
        and scores.dtype == reference.dtype == np.float32
        and hashlib.sha256(scores).hexdigest() == expected
        and scores.tobytes() == reference.tobytes(),
        "Detector replay mismatch",
    )


def run():
    import cv2
    import onnxruntime as ort

    if OUTPUT.exists():
        raise FileExistsError(OUTPUT)
    meta = read(fei.OUTPUT / "metadata.json")
    require(
        meta["geometry_sha256"] == GEOMETRY
        and meta["ordered_rgb_hashes_sha256"] == RGB
        and meta["buffalo_sc_sha256"] == fei.BUFFALO
        and tuple(meta["archive_sha256"]) == fei.ARCHIVES
        and meta["threshold"] == fei.MIN_SCORE,
        "Wrong FEI reference dataset",
    )
    reference = np.load(fei.OUTPUT / "geometry.npy", allow_pickle=False)
    cv2.setNumThreads(1)
    torch.set_num_threads(2)
    net = frozen_model()
    opts = ort.SessionOptions()
    opts.intra_op_num_threads = opts.inter_op_num_threads = 1
    with fei.verified(fei.ROOT / "buffalo_sc.zip", fei.BUFFALO) as models:
        detector = ort.InferenceSession(
            models.read("det_500m.onnx"), opts, providers=["CPUExecutionProvider"]
        )
    crops, scores = replay(detector)
    verify_geometry(scores, reference, GEOMETRY)
    valid = scores[:, :, 0] >= fei.MIN_SCORE
    images = crops[valid]
    vectors = np.zeros((200, 14, 512), dtype=np.float32)
    vectors[valid] = encode(images, net, "cuda")
    require(
        np.allclose(np.linalg.norm(vectors, axis=-1), valid, atol=1e-5),
        "Invalid A0 embeddings",
    )
    meta.update(
        encoder="A0_frozen",
        embedding="A0 seed 43 epoch 77, 112x112 ArcFace similarity alignment, RGB (x-127.5)/127.5",
        device="cuda",
        detector_device="CPU",
        versions={
            "torch": str(torch.__version__),
            "cuda": torch.version.cuda,
            "onnxruntime": ort.__version__,
            "opencv": cv2.__version__,
            "numpy": np.__version__,
        },
        checkpoint_sha256=CHECKPOINT_SHA256,
        sha256=hashlib.sha256(vectors).hexdigest(),
        valid_crop_sha256=hashlib.sha256(images).hexdigest(),
    )
    OUTPUT.mkdir(parents=True)
    np.save(OUTPUT / "embeddings.npy", vectors, allow_pickle=False)
    np.save(OUTPUT / "geometry.npy", scores, allow_pickle=False)
    write_json(OUTPUT / "metadata.json", meta)
    print(f"Encoded {len(images)} FEI crops using A0_frozen", flush=True)


if __name__ == "__main__":
    run()
