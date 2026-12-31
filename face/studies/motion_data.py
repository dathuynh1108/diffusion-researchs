"""Private MS1MV2 motion probe. Original RGB for embeddings and padded RGB for SCRFD."""

import argparse
import hashlib
import io
import zipfile
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import torch
from PIL import Image

from ..artifacts import write_json
from . import distance_real_data as source
from . import pose_data, pose_fei, pose_fei_local
from .connectivity_data import CHECKPOINT_SHA256
from .positive_eval import _digest
from .score import read, require

OUTPUT = Path("runs/face-motion-v1/real")
REPLICA = OUTPUT.with_name("replica")
START = 3520
PEOPLE = 2000
VIEWS = 16
RESERVE = 240
SIZE = 160
MIN_SCORE = 0.5
MAX_NCC = 0.95


def selection(table, start=START, count=PEOPLE, reserve=RESERVE):
    n, draw = source.selection(table, count=start + count + reserve, views=20, seed=7301)
    require(len({person for person, _ in draw}) == len(draw), "Repeated nominal label")
    return n, draw[start:]


def records(folder=Path("data/ms1mv2"), *, replica=False):
    archive = folder / source.ARCHIVE
    manifest = read(folder / "manifest.json")
    require(
        manifest["archive"] == source.ARCHIVE
        and manifest["all_crc32_verified"]
        and manifest["identity_ranges_verified"]
        and manifest["identities"] == source.CLASSES
        and manifest["training_images"] == source.IMAGES
        and manifest["size"] == archive.stat().st_size == source.ARCHIVE_BYTES
        and manifest["sha256"] == source.SOURCE_SHA256 == _digest(archive),
        "Unexpected MS1MV2 source",
    )
    print("Verified MS1MV2 SHA-256", flush=True)
    with zipfile.ZipFile(archive) as z:
        offsets, table = source._index(z, manifest)
        # Retain the first draw in memory during replication for a pixel overlap
        # check without extra passes over the source. Neither draw filters the other.
        count = PEOPLE + (PEOPLE + RESERVE if replica else 0)
        eligible, draw = selection(table, count=count)
        return eligible, draw, source._compressed(z, offsets, draw)


def unique(keys, compressed, seen, count=VIEWS):
    """Return a complete, duplicate-screened row or leave the global RGB set untouched."""
    selected, pending, skipped = [], set(), Counter()
    thumbnails = np.empty((count, 256), dtype=np.float64)
    for key in keys:
        with Image.open(io.BytesIO(compressed[int(key)])) as im:
            require(im.format == "JPEG" and im.size == (112, 112), "Invalid input")
            image = im.convert("RGB")
            rgb = np.asarray(image)
            digest = hashlib.sha256(rgb).digest()
            if digest in seen or digest in pending:
                skipped["exact"] += 1
                continue
            gray = image.convert("L").resize((16, 16), Image.Resampling.BOX)
            vector = np.asarray(gray, dtype=np.float64).reshape(-1)
        vector -= vector.mean()
        norm = np.linalg.norm(vector)
        if norm == 0:
            skipped["flat"] += 1
            continue
        vector /= norm
        if np.any(thumbnails[: len(selected)] @ vector > MAX_NCC):
            skipped["near"] += 1
            continue
        thumbnails[len(selected)] = vector
        pending.add(digest)
        selected.append(rgb)
        if len(selected) == count:
            seen.update(pending)
            return selected, skipped
    return None, skipped


def panel(draw, compressed):
    pixels = np.empty((PEOPLE, VIEWS, 112, 112, 3), dtype=np.uint8)
    seen, skipped = set(), Counter(exact=0, near=0, flat=0, exhausted=0)
    reserve = iter(draw[PEOPLE:])
    for i, (_, keys) in enumerate(draw[:PEOPLE]):
        while True:
            row, failures = unique(keys, compressed, seen, count=VIEWS)
            skipped.update(failures)
            if row is not None:
                pixels[i] = row
                break
            skipped["exhausted"] += 1
            extra = next(reserve, None)
            require(extra is not None, "Reserve exhausted")
            keys = extra[1]
    require(len(seen) == PEOPLE * VIEWS, "Incomplete image set")
    print("Skips", dict(skipped), flush=True)
    return pixels, dict(skipped)


def proposal(outputs):
    level = max(range(3), key=lambda j: outputs[j].max())
    stride = 8 << level
    scores = outputs[level].ravel()
    require(len(scores) == 2 * (SIZE // stride) ** 2, "Unexpected detector anchors")
    idx = int(scores.argmax())
    confidence = float(scores[idx])
    require(0 <= confidence <= 1, "Bad SCRFD score")
    if confidence < MIN_SCORE:
        return 0.0, 0.0
    y, x = divmod(idx // 2, SIZE // stride)
    offsets = outputs[6 + level].reshape(-1, 5, 2)[idx]
    points = (offsets.astype(np.float64) + [x, y]) * stride
    left, right, nose = points[:3]
    distance = np.linalg.norm(right - left)
    if not np.isfinite(points).all() or distance < 1:
        return 0.0, 0.0
    return confidence, (nose[0] - (left[0] + right[0]) / 2) / distance


def geometry(images, workers=6):
    """Return score and signed nose offset for aligned RGB uint8 [..., 112, 112, 3]."""
    import onnxruntime as ort

    require(images.shape[-3:] == (112, 112, 3) and images.dtype == np.uint8, "Wrong input")
    opts = ort.SessionOptions()
    opts.intra_op_num_threads = opts.inter_op_num_threads = 1
    opts.log_severity_level = 3
    with pose_fei.verified(pose_data.MODEL, pose_fei.BUFFALO) as models:
        detector = ort.InferenceSession(
            models.read("det_500m.onnx"), opts, providers=["CPUExecutionProvider"]
        )

    def one(image):
        canvas = np.full((1, 3, SIZE, SIZE), -127.5 / 128, dtype=np.float32)
        edge = (SIZE - 112) // 2
        planes = image.transpose(2, 0, 1).astype(np.float32)
        canvas[0, :, edge:-edge, edge:-edge] = (planes - 127.5) / 128
        return proposal(detector.run(None, {"input.1": canvas}))

    with ThreadPoolExecutor(workers) as pool:
        results = list(pool.map(one, images.reshape(-1, 112, 112, 3)))
    return np.asarray(results, dtype=np.float32).reshape(*images.shape[:-3], 2)


@torch.inference_mode()
def mbf_features(images, model):
    """Small CPU batches keep MobileFaceNet's working set within cache."""
    vectors = np.empty((len(images), 512), dtype=np.float32)
    for start in range(0, len(images), 16):
        batch = torch.from_numpy(images[start : start + 16]).permute(0, 3, 1, 2).contiguous()
        vectors[start : start + 16] = model(batch.float().sub_(127.5).div_(127.5)).numpy()
        if (start + 16) % 8000 == 0:
            print(f"MBF {start + 16} / {len(images)}", flush=True)
    return vectors


def replica_panel(draw, compressed, first):
    """Reproduce the original sample, then count overlaps without altering either sample."""
    length = PEOPLE + RESERVE
    require(len(draw) == 2 * length, "Incomplete replica draw")
    require(len({s for s, _ in draw}) == len(draw), "Repeated label across draws")
    original, _ = panel(draw[:length], compressed)
    require(hashlib.sha256(original).hexdigest() == first, "First draw RGB mismatch")
    hashes = {hashlib.sha256(image).digest() for row in original for image in row}
    del original
    pixels, skipped = panel(draw[length:], compressed)
    overlap = sum(hashlib.sha256(image).digest() in hashes for row in pixels for image in row)
    print("Shared decoded RGB images across panels:", overlap, flush=True)
    return pixels, skipped, overlap


def prepare(raw, *, replica=False):
    output = REPLICA if replica else OUTPUT
    if output.exists():
        raise FileExistsError(output)
    torch.set_num_threads(1)
    eligible, draw, compressed = raw
    start = START
    audit = {}
    if replica:
        start += PEOPLE + RESERVE
        first = read(OUTPUT / "metadata.json")["ordered_rgb_sha256"]
        pixels, skipped, overlap = replica_panel(draw, compressed, first)
        audit = {"first_ordered_rgb_sha256": first, "cross_panel_exact_rgb_overlap": overlap}
    else:
        require(len(draw) == PEOPLE + RESERVE, "Expected one panel")
        pixels, skipped = panel(draw, compressed)
    compressed.clear()
    images = pixels.reshape(-1, 112, 112, 3)
    model, version = pose_data.mbf_net()
    with ThreadPoolExecutor(1) as pool:
        detection = pool.submit(geometry, pixels, 2)
        a0 = pose_data.encode(images, pose_fei_local.frozen_model(), "cuda")
        print("Encoded frozen A0", flush=True)
        mbf = mbf_features(images, model)
        scores = detection.result()
    ok = scores[..., 0] >= MIN_SCORE
    require(np.isfinite(scores).all() and ok.any(), "No usable geometry")
    metadata = {
        "source_sha256": source.SOURCE_SHA256,
        "checkpoint_sha256": CHECKPOINT_SHA256,
        "buffalo_sc_sha256": pose_fei.BUFFALO,
        "mbf_weights_sha256": pose_data.MBF,
        "ordered_rgb_sha256": hashlib.sha256(pixels).hexdigest(),
        "sampling_seed": source.SEED,
        "eligible_ids": eligible,
        "sampled_ids": PEOPLE,
        "views_per_id": VIEWS,
        "unique_images": len(images),
        "permutation_range": [start, start + PEOPLE],
        "reserve_range": [start + PEOPLE, start + PEOPLE + RESERVE],
        **audit,
        "selection": "Half-open positions in E5 permutation of labels with at least 20 images. "
        "Replace incomplete rows in place with successive reserve rows.",
        "screen": "Global exact RGB, then within-person 16x16 BOX grayscale NCC > 0.95 "
        "versus previous accepted views. Count skips including rejected rows.",
        "skipped": skipped,
        "geometry": "SCRFD-500M on centered original RGB with 24 black border pixels. "
        "Top score >= 0.5 and signed horizontal nose offset / interocular distance, "
        "zero both values for failures. Embeddings always use original unpadded 112 RGB.",
        "accepted": int(ok.sum()),
        "failed": int((~ok).sum()),
        "proxy_q10_median_q90": np.quantile(scores[..., 1][ok], [0.1, 0.5, 0.9]).tolist(),
        "a0": "A0_frozen epoch 77 seed 43 CUDA batch 128",
        "mbf": "w600k_mbf CPU batch 16",
        "versions": {
            "numpy": np.__version__,
            "pillow": Image.__version__,
            "torch": str(torch.__version__),
            "onnxruntime": version,
        },
    }
    output.parent.mkdir(exist_ok=True, parents=True)
    with TemporaryDirectory(dir=output.parent) as tmp:
        folder = Path(tmp)
        for name, vectors in (("mbf", mbf), ("a0", a0), ("geometry", scores)):
            if name != "geometry":
                require(
                    vectors.dtype == np.float32
                    and np.allclose(np.linalg.norm(vectors, axis=-1), 1, atol=1e-5),
                    "Unexpected embedding norms",
                )
                vectors = vectors.reshape(PEOPLE, VIEWS, 512)
            metadata[name + "_sha256"] = hashlib.sha256(vectors).hexdigest()
            np.save(folder / (name + ".npy"), vectors, allow_pickle=False)
        write_json(folder / "metadata.json", metadata)
        folder.rename(output)
    print("Saved private cache. Detections", metadata["accepted"], flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--replica", action="store_true", help="Use the next independent draw")
    replica = parser.parse_args().replica
    output = REPLICA if replica else OUTPUT
    if output.exists():
        raise FileExistsError(output)
    if replica and not (OUTPUT / "metadata.json").is_file():
        raise FileNotFoundError("Prepare the original panel before the replica")
    prepare(records(replica=replica), replica=replica)
