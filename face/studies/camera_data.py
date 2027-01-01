"""Prepare private, aligned MUCT views and MobileFaceNet vectors without identifiers."""

import argparse
import hashlib
import json
import re
import tarfile
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from . import pose_fei

ARCHIVES = {
    "a": "17567acbf244c6b3cb15382c268a1c581593b1a8b3f3a38fde08be1f2dac0414",
    "b": "69a8c97801e115619ac0bc03e40f41e12c610fdd3fdc04ca772f4d2d8ee81951",
    "c": "7c78d093b7105e7b0b95420c9c8609faec2423a3e208772e21b79365cc35f4d9",
    "d": "f12ae82d90687b0928efb8038e0aa272153af727b07f907586cb9b9b345f61a4",
    "e": "2b8aae193a6c7dc21ebfe1e1da2d1fdc4d0af853c7d88ef5b5f39cfd2b721775",
}
SUBJECTS = 276
PER_CAMERA = 751


def _key(name, camera):
    # The optional suffix varies between cameras. Only the three digits and
    # lighting code identify a synchronized set of five exposures.
    match = re.fullmatch(r"jpg/i([0-9]{3})([q-z])([a-e])(?:-[a-zA-Z0-9]+)?\.jpg", name)
    if not match or match[3] != camera:
        raise ValueError("Invalid MUCT camera member")
    return int(match[1]), match[2]


def _read(data, camera):
    path = data / "muct" / f"muct-{camera}-jpg-v1.tar.gz"
    frames = {}
    with path.open("rb") as stream:
        if hashlib.file_digest(stream, "sha256").hexdigest() != ARCHIVES[camera]:
            raise ValueError("MUCT archive checksum mismatch")
        stream.seek(0)
        with tarfile.open(fileobj=stream, mode="r|gz") as source:
            for member in source:
                if not member.isfile():
                    raise ValueError("Expected regular MUCT images")
                key = _key(member.name, camera)
                if key in frames:
                    raise ValueError("Duplicate MUCT camera position")
                frames[key] = source.extractfile(member).read()
    if len(frames) != PER_CAMERA:
        raise ValueError("Incomplete MUCT camera")
    return frames


def _positions(keys):
    lights = defaultdict(list)
    for person, light in keys:
        lights[person].append(light)
    if len(lights) != SUBJECTS or any(len(v) not in (2, 3) for v in lights.values()):
        raise ValueError("Unexpected MUCT subject or lighting counts")
    return {
        (person, light): (row, side)
        for row, person in enumerate(sorted(lights))
        for side, light in enumerate((min(lights[person]), max(lights[person])))
    }


def _frame(raw, selected, detector, recognizer):
    import cv2

    bgr = cv2.imdecode(np.frombuffer(raw, np.uint8), cv2.IMREAD_COLOR)
    if bgr is None or bgr.shape != (640, 480, 3):
        raise ValueError("Expected 640-high by 480-wide MUCT JPEG")
    rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
    digest = hashlib.sha256(rgb).digest()
    if not selected:
        return digest, None, None, None
    canvas = np.zeros((640, 640, 3), dtype=np.uint8)
    canvas[:640, :480] = rgb
    tensor = (canvas.astype(np.float32) - 127.5) / 128
    score, points = pose_fei.detect(
        detector.run(None, {"input.1": tensor.transpose(2, 0, 1)[None]})
    )
    if points is None:
        return digest, score, None, None
    matrix, _ = pose_fei.geometry(points)
    crop = cv2.warpAffine(rgb, matrix, (112, 112), flags=cv2.INTER_LINEAR)
    tensor = (crop.astype(np.float32) - 127.5) / 127.5
    z = recognizer.run(None, {"input.1": tensor.transpose(2, 0, 1)[None]})[0][0]
    norm = np.linalg.norm(z)
    if z.shape != (512,) or not np.isfinite(norm) or norm < 1e-8:
        raise ValueError("Invalid MobileFaceNet vector")
    return digest, score, crop, z / norm


def _extract(data, detector, recognizer):
    shape = (SUBJECTS, 2, len(ARCHIVES))
    scores = np.full(shape, np.nan, dtype=np.float32)
    crops = np.empty((*shape, 112, 112, 3), dtype=np.uint8)
    vectors = np.empty((*shape, 512), dtype=np.float32)
    pixels = set()
    keys = None
    with ThreadPoolExecutor(max_workers=4) as pool:
        for col, camera in enumerate(ARCHIVES):
            frames = _read(data, camera)
            if keys is None:
                keys = set(frames)
                positions = _positions(keys)
            elif frames.keys() != keys:
                raise ValueError("MUCT camera keys disagree")
            pending = {
                key: pool.submit(_frame, raw, key in positions, detector, recognizer)
                for key, raw in frames.items()
            }
            for key, future in pending.items():
                digest, score, crop, vector = future.result()
                if digest in pixels:
                    raise ValueError("Duplicate decoded MUCT RGB pixels")
                pixels.add(digest)
                if key in positions:
                    index = (*positions[key], col)
                    scores[index] = score
                    if crop is not None:
                        crops[index], vectors[index] = crop, vector
            del pending, frames
            print(f"Verified MUCT camera {camera}", flush=True)
    if not np.isfinite(scores).all():
        raise ValueError("Incomplete detection scores")
    ok = scores >= pose_fei.MIN_SCORE
    keep = ok.all(axis=(1, 2))
    if not keep.any() or not np.allclose(
        np.linalg.norm(vectors[keep], axis=-1), 1, rtol=0, atol=1e-6
    ):
        raise ValueError("Expected complete MUCT rows with unit vectors")
    audit = {
        "source_images": len(pixels),
        "duplicate_rgb": 0,
        "subjects": SUBJECTS,
        "selected_images": scores.size,
        "failed_detections": int((~ok).sum()),
        "failures_by_light_camera": (~ok).sum(axis=0).tolist(),
        "excluded_subjects": int((~keep).sum()),
        "complete_people": int(keep.sum()),
        "retained_images": int(ok[keep].size),
    }
    return crops[keep], vectors[keep], audit


def run(data: Path, out: Path):
    if out.exists():
        raise FileExistsError(out)
    import cv2
    import onnxruntime as ort

    cv2.setNumThreads(1)
    opts = ort.SessionOptions()
    opts.intra_op_num_threads = opts.inter_op_num_threads = 1
    with pose_fei.verified(data / "buffalo_sc.zip", pose_fei.BUFFALO) as models:
        detector, recognizer = (
            ort.InferenceSession(
                models.read(name), opts, providers=["CPUExecutionProvider"]
            )
            for name in ("det_500m.onnx", "w600k_mbf.onnx")
        )
    crops, mobile, audit = _extract(data, detector, recognizer)
    metadata = {
        **audit,
        "archive_sha256": ARCHIVES,
        "buffalo_sc_sha256": pose_fei.BUFFALO,
        "order": "numeric subject, first/last available light alphabetically, camera a-e",
        "threshold": pose_fei.MIN_SCORE,
        "detector": "det_500m top-1, portrait RGB at top left of zero-padded 640 square",
        "alignment": "five-point similarity, RGB 112x112, linear interpolation",
        "encoder": "w600k_mbf, RGB (x-127.5)/127.5, L2 normalized",
        "versions": {
            "onnxruntime": ort.__version__,
            "opencv": cv2.__version__,
            "numpy": np.__version__,
        },
    }
    out.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=out.parent, prefix=".muct-") as tmp:
        stage = Path(tmp)
        for name, array in (("crops", crops), ("mobile", mobile)):
            path = stage / f"{name}.npy"
            np.save(path, array, allow_pickle=False)
            path.chmod(0o600)
            with path.open("rb") as stream:
                metadata[name] = {
                    "shape": list(array.shape),
                    "dtype": str(array.dtype),
                    "file_sha256": hashlib.file_digest(stream, "sha256").hexdigest(),
                }
        (stage / "metadata.json").write_text(
            json.dumps(metadata, indent=2) + "\n", encoding="utf-8"
        )
        stage.rename(out)
    return metadata


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    print(json.dumps(run(**vars(parser.parse_args())), indent=2))


if __name__ == "__main__":
    main()
