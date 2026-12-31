"""Local FEI original-view probe. Research only, no redistribution of data or cache.

Put originalimages_part{1,2,3,4}.zip from https://fei.edu.br/~cet/facedatabase.html
in data/face-pose/fei and the official InsightFace buffalo_sc.zip one level above.
Run python -m face.studies.pose_fei with onnxruntime and opencv-python-headless.
"""

import hashlib
import json
import re
import zipfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np

ROOT = Path("data/face-pose")
OUTPUT = Path("runs/face-manifold-v1/fei_data")
ARCHIVES = (
    "1d0b0ebe94278a5677edc450251f91450dadb821d9774edc111ad1be0e7475ed",
    "993c2a48ac38c64824c619cbcdb0700598786aa2fa20a76f4b199457c8662e69",
    "65d282b338001e4ece78944b751d5d78d94eddfacf2c734cf8530bcd6435e252",
    "dd82ed2b475781dd4e829fb964923eb3a69e6f413f0e05ae694e65fce9fbe44f",
)
BUFFALO = "57d31b56b6ffa911c8a73cfc1707c73cab76efe7f13b675a05223bf42de47c72"
TEMPLATE = np.array(
    [
        [38.2946, 51.6963],
        [73.5318, 51.5014],
        [56.0252, 71.7366],
        [41.5493, 92.3655],
        [70.7299, 92.2041],
    ],
    dtype=np.float64,
)
MIN_SCORE = 0.5


def verified(path, digest):
    with path.open("rb") as f:
        if hashlib.file_digest(f, "sha256").hexdigest() != digest:
            raise ValueError("Unexpected archive checksum")
    return zipfile.ZipFile(path)


def position(name):
    match = re.fullmatch(r"([1-9][0-9]{0,2})-(0[1-9]|1[0-4])\.jpg", name)
    if not match or int(match[1]) > 200:
        raise ValueError("Unexpected FEI member")
    return int(match[1]) - 1, int(match[2]) - 1


def detect(outputs):
    """Highest confidence SCRFD proposal. Top one is unchanged by greedy NMS."""
    level = max(range(3), key=lambda i: outputs[i].max())
    scores = outputs[level].reshape(-1)
    idx = int(scores.argmax())
    score = float(scores[idx])
    if not np.isfinite(score) or not 0 <= score <= 1:
        raise ValueError("Bad SCRFD score")
    if score < MIN_SCORE:
        return score, None
    stride = 8 << level
    # Two anchors at each grid point, zero offset for the 500M detector.
    y, x = divmod(idx // 2, 640 // stride)
    offsets = outputs[6 + level].reshape(-1, 5, 2)[idx]
    return score, (offsets.astype(np.float64) + [x, y]) * stride


def geometry(points):
    """Five-point similarity fit plus normalized horizontal displacement in source pixels."""
    left, right, nose = points[:3]
    distance = np.linalg.norm(right - left)
    if not np.isfinite(points).all() or distance < 1:
        raise ValueError("Unusable landmarks")
    proxy = (nose[0] - (left[0] + right[0]) / 2) / distance
    x, y = (points - points.mean(axis=0)).T
    u, v = (TEMPLATE - TEMPLATE.mean(axis=0)).T
    var = x @ x + y @ y
    a = (x @ u + y @ v) / var
    b = (x @ v - y @ u) / var
    matrix = np.array([[a, -b], [b, a]])
    shift = TEMPLATE.mean(axis=0) - matrix @ points.mean(axis=0)
    return np.column_stack((matrix, shift)), proxy


def aligned_crop(jpeg, detector):
    import cv2

    bgr = cv2.imdecode(np.frombuffer(jpeg, dtype=np.uint8), cv2.IMREAD_COLOR)
    if bgr is None or bgr.shape != (480, 640, 3):
        raise ValueError("Unexpected FEI dimensions")
    rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
    fingerprint = hashlib.sha256(rgb).digest()
    canvas = np.zeros((640, 640, 3), dtype=np.uint8)
    canvas[:480] = rgb
    tensor = (canvas.astype(np.float32) - 127.5) / 128
    score, points = detect(detector.run(None, {"input.1": tensor.transpose(2, 0, 1)[None]}))
    if points is None:
        return fingerprint, None, (score, 0)
    matrix, proxy = geometry(points)
    crop = cv2.warpAffine(rgb, matrix, (112, 112), flags=cv2.INTER_LINEAR)
    return fingerprint, crop, (score, proxy)


def encode(jpeg, detector, recognizer):
    fingerprint, crop, scores = aligned_crop(jpeg, detector)
    if crop is None:
        return fingerprint, None, scores
    tensor = (crop.astype(np.float32) - 127.5) / 127.5
    vector = recognizer.run(None, {"input.1": tensor.transpose(2, 0, 1)[None]})[0][0]
    norm = np.linalg.norm(vector)
    if vector.shape != (512,) or not np.isfinite(norm) or norm < 1e-8:
        raise ValueError("Bad recognition output")
    return fingerprint, vector / norm, scores


def summarize(scores):
    confidence, proxy = scores.T
    ok = confidence >= MIN_SCORE
    values = proxy[ok]
    return {
        "accepted": int(ok.sum()),
        "failed": int((~ok).sum()),
        "mean_confidence_accepted": float(confidence[ok].mean()) if ok.any() else None,
        "proxy_q10_median_q90": np.quantile(values, [0.1, 0.5, 0.9]).tolist() if ok.any() else [],
    }


def run():
    import cv2
    import onnxruntime as ort

    cv2.setNumThreads(1)
    opts = ort.SessionOptions()
    opts.intra_op_num_threads = opts.inter_op_num_threads = 1
    with verified(ROOT / "buffalo_sc.zip", BUFFALO) as models:
        detector, recognizer = (
            ort.InferenceSession(models.read(name), opts, providers=["CPUExecutionProvider"])
            for name in ("det_500m.onnx", "w600k_mbf.onnx")
        )
    vectors = np.zeros((200, 14, 512), dtype=np.float32)
    scores = np.zeros((200, 14, 2), dtype=np.float32)
    pixels = {}
    with ThreadPoolExecutor(6) as workers:
        for i, digest in enumerate(ARCHIVES, 1):
            with verified(ROOT / "fei" / f"originalimages_part{i}.zip", digest) as source:
                pending = [
                    (
                        position(entry.filename),
                        workers.submit(encode, source.read(entry), detector, recognizer),
                    )
                    for entry in source.infolist()
                ]
                for key, future in pending:
                    if key in pixels:
                        raise ValueError("Duplicate FEI position")
                    pixels[key], vector, scores[key] = future.result()
                    if vector is not None:
                        vectors[key] = vector
            print(f"Processed {len(pixels)} / 2800 FEI views", flush=True)
    if len(pixels) != 2800 or len(set(pixels.values())) != 2800:
        raise ValueError("Incomplete or duplicated RGB panel")
    ok = scores[:, :, 0] >= MIN_SCORE
    if not np.allclose(np.linalg.norm(vectors, axis=-1), ok, atol=1e-5):
        raise ValueError("Unexpected embedding norms")
    metadata = {
        "source": "https://fei.edu.br/~cet/facedatabase.html",
        "archive_sha256": ARCHIVES,
        "buffalo_sc_sha256": BUFFALO,
        "ordered_rgb_hashes_sha256": hashlib.sha256(
            b"".join(pixels[k] for k in sorted(pixels))
        ).hexdigest(),
        "order": "Numeric subject then view, 1-based files, 0-based arrays",
        "embedding": "w600k_mbf 112x112 ArcFace similarity alignment, RGB (x-127.5)/127.5",
        "detector": (
            "det_500m 640 top-1, RGB (x-127.5)/128, zero bottom padding before normalization"
        ),
        "threshold": MIN_SCORE,
        "geometry": ["top score", "(nose x - eye midpoint x) / eye distance, positive image right"],
        "failure": "Score < threshold, both embedding and proxy are zero",
        "device": "CPU",
        "versions": {
            "onnxruntime": ort.__version__,
            "opencv": cv2.__version__,
            "numpy": np.__version__,
        },
        "shape": list(vectors.shape),
        "sha256": hashlib.sha256(vectors).hexdigest(),
        "geometry_sha256": hashlib.sha256(scores).hexdigest(),
        "total": summarize(scores.reshape(-1, 2)),
        "complete_people": int(ok.all(axis=1).sum()),
        "views": {str(j + 1): summarize(scores[:, j]) for j in range(14)},
    }
    OUTPUT.mkdir(parents=True, exist_ok=True)
    np.save(OUTPUT / "embeddings.npy", vectors)
    np.save(OUTPUT / "geometry.npy", scores)
    (OUTPUT / "metadata.json").write_text(json.dumps(metadata, indent=2) + "\n", encoding="utf-8")
    print(metadata["total"], flush=True)


if __name__ == "__main__":
    run()
