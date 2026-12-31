"""Build a private research-only MS1MV2 R5 cache from the locally verified release."""

import argparse
import hashlib
import io
import platform
import struct
import zipfile
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import torch
from PIL import Image

from ..artifacts import inference_model, write_json
from . import connectivity_data as data
from .positive_eval import _digest
from .score import TRAINING, checked_snapshot, read, require

ARCHIVE = "faces_emore.zip"
SOURCE_SHA256 = "c07d6444e940ed3a1f59917195951acb1e5a4e7d55a8324382ef700876749e5f"
ARCHIVE_BYTES = 13247758075
IMAGES = 5822653
CLASSES = 85742
SEED = 7301
PEOPLE = 3200
VIEWS = 20
MAGIC = 0xCED7230A
REC = "faces_emore/train.rec"
IDX = "faces_emore/train.idx"


def _skip(stream, count):
    require(count >= 0, "Expected ordered offsets")
    while count:
        chunk = stream.read(min(count, 4 << 20))
        require(len(chunk) > 0, "Truncated RecordIO")
        count -= len(chunk)


def _ranges(raw, images, classes):
    """Identity ranges use one-based image keys and an exclusive upper bound."""
    dtype = np.dtype(
        [
            ("magic", "<u4"),
            ("size", "<u4"),
            ("flag", "<u4"),
            ("padding", "V20"),
            ("start", "<f4"),
            ("stop", "<f4"),
        ]
    )
    table = np.frombuffer(raw, dtype=dtype)
    require(
        len(table) == classes + 1
        and np.all(table["magic"] == MAGIC)
        and np.all(table["size"] == 32)
        and np.all(table["flag"] == 2),
        "Invalid metadata record",
    )
    x = np.stack((table["start"], table["stop"]), axis=1)
    require(np.isfinite(x).all() and np.array_equal(x, np.floor(x)), "Invalid identity ranges")
    x = x.astype(np.int64)
    require(
        tuple(x[-1]) == (images + 1, images + 1 + classes)
        and x[0, 0] == 1
        and (x[:, 1] > x[:, 0]).all()
        and np.array_equal(x[:-1, 1], x[1:, 0]),
        "Noncontiguous identity table",
    )
    return x[:-1]


def _index(archive, manifest):
    require(archive.read("faces_emore/property").strip() == b"85742,112,112", "Wrong property")
    with archive.open(IDX) as stream:
        rows = np.loadtxt(stream, dtype=np.int64)
    total = IMAGES + CLASSES + 1
    require(
        rows.shape == (total, 2)
        and np.array_equal(rows[:-1, 0], np.arange(1, total))
        and rows[-1, 0] == 0
        and rows[0, 1] == 0
        and (np.diff(rows[:, 1]) > 0).all()
        and (np.diff(rows[IMAGES:, 1]) == 40).all(),
        "Unexpected RecordIO index",
    )
    offsets = rows[:, 1].copy()
    del rows
    print("Verified index. Streaming to the identity table.", flush=True)
    with archive.open(REC) as stream:
        _skip(stream, int(offsets[IMAGES]))
        table = _ranges(stream.read(), IMAGES, CLASSES)
    histogram = np.bincount(table[:, 1] - table[:, 0])
    require(
        {str(i): int(n) for i, n in enumerate(histogram) if n}
        == manifest["images_per_identity_histogram"],
        "Different identity histogram",
    )
    return offsets, table


def _image(raw, key, expected):
    """Read a single unfragmented JPEG record, refusing any mismatch."""
    require(len(raw) >= 35, "Short image record")
    magic, size, flag, label, rid, _ = struct.unpack_from("<IIIfQQ", raw)
    require(
        magic == MAGIC
        and size >> 29 == 0
        and len(raw) == 8 + ((size + 3) // 4) * 4
        and flag == 0
        and rid == key
        and label == expected,
        "Image record metadata mismatch",
    )
    require(raw[32:34] == b"\xff\xd8", "Expected JPEG record")
    return raw[32 : 8 + size]


def selection(table, count=PEOPLE, views=VIEWS, seed=SEED):
    eligible = np.flatnonzero(table[:, 1] - table[:, 0] >= views)
    require(len(eligible) >= count, "Insufficient eligible identities")
    rng = np.random.default_rng(seed)
    chosen = rng.permutation(eligible)[:count]
    # A full permutation gives deterministic replacement order on exact RGB collisions.
    return len(eligible), [(int(s), rng.permutation(np.arange(*table[s]))) for s in chosen]


def _compressed(archive, offsets, draw):
    """Keep only the selected identities' compressed records, ordered by file position."""
    result = {}
    with archive.open(REC) as stream:
        for i, (subject, keys) in enumerate(sorted(draw), 1):
            first, last = int(keys.min()), int(keys.max())
            _skip(stream, int(offsets[first - 1]) - stream.tell())
            block = stream.read(int(offsets[last] - offsets[first - 1]))
            for key in range(first, last + 1):
                lo, hi = offsets[key - 1 : key + 1] - offsets[first - 1]
                result[key] = _image(block[lo:hi], key, subject)
            if i % 800 == 0:
                print(f"Streamed {i} selected identities", flush=True)
    return result


def _records(folder):
    source = folder / ARCHIVE
    meta = read(folder / "manifest.json")
    require(
        meta["archive"] == ARCHIVE
        and meta["all_crc32_verified"]
        and meta["identity_ranges_verified"]
        and meta["identities"] == CLASSES
        and meta["training_images"] == IMAGES
        and meta["size"] == source.stat().st_size == ARCHIVE_BYTES
        and meta["sha256"] == SOURCE_SHA256 == _digest(source),
        "Unverified MS1MV2 archive",
    )
    print("Verified MS1MV2 archive SHA-256", flush=True)
    with zipfile.ZipFile(source) as archive:
        offsets, table = _index(archive, meta)
        # Read a deterministic reserve in the same streaming pass. Its images
        # stay compressed unless a sampled identity cannot fill its slot.
        eligible, draw = selection(table, count=PEOPLE + 320)
        print(f"Eligible identities: {eligible}. Streaming selected records.", flush=True)
        records = _compressed(archive, offsets, draw)
    return eligible, draw, records


def _unique(keys, records, seen, count=VIEWS):
    selected = []
    pending = set()
    skipped = 0
    for key in keys:
        with Image.open(io.BytesIO(records[int(key)])) as im:
            require(im.format == "JPEG" and im.size == (112, 112), "Wrong JPEG size")
            rgb = np.array(im.convert("RGB"), dtype=np.uint8)
        digest = hashlib.sha256(rgb).digest()
        if digest in seen or digest in pending:
            skipped += 1
            continue
        pending.add(digest)
        selected.append(rgb)
        if len(selected) == count:
            seen.update(pending)
            return selected, skipped
    return None, skipped


def _encode(net, draw, records, device):
    seen = set()
    digest = hashlib.sha256()
    replaced = affected = exhausted = rejected_duplicates = 0
    reserve = iter(draw[PEOPLE:])
    vectors = []
    for start in range(0, PEOPLE, 160):
        batch = draw[start : min(start + 160, PEOPLE)]
        panel = data._Panel()
        for i, (_, keys) in enumerate(batch):
            images, skipped = _unique(keys, records, seen)
            while images is None:
                exhausted += 1
                rejected_duplicates += skipped
                other = next(reserve, None)
                require(other is not None, "Insufficient replacement identities")
                images, skipped = _unique(other[1], records, seen)
            replaced += skipped
            affected += int(skipped > 0)
            for rgb in images:
                digest.update(hashlib.sha256(rgb).digest())
                panel.rgb.append(rgb)
                panel.labels.append(i)
        z, _ = data._encode(net, panel, range(len(batch)), VIEWS, device, 128)
        vectors.append(z)
        if (start + len(batch)) % 800 == 0:
            print(f"Encoded {start + len(batch)} identities", flush=True)
    require(len(seen) == PEOPLE * VIEWS, "Unexpected unique image count")
    return (
        np.concatenate(vectors),
        digest.hexdigest(),
        replaced,
        affected,
        exhausted,
        rejected_duplicates,
    )


def prepare(folder, model_path, output, device):
    if output.exists():
        raise FileExistsError(output)
    require(_digest(model_path) == data.CHECKPOINT_SHA256, "Wrong A0 endpoint")
    run = read(model_path.with_name("run.json"))
    require(
        run["fingerprints"] == TRAINING
        and run["config"]["seed"] == 43
        and run["config"]["experiment"] == "A0",
        "Wrong training provenance",
    )
    net = inference_model(checked_snapshot(model_path, run, 77))
    eligible, draw, records = _records(folder)
    if device == "cuda":
        torch.backends.cudnn.allow_tf32 = True
        torch.backends.cuda.matmul.allow_tf32 = False
    z, ordered, skipped, affected, exhausted, rejected_duplicates = _encode(
        net.to(device), draw, records, device
    )
    output.parent.mkdir(exist_ok=True, parents=True)
    with TemporaryDirectory(dir=output.parent) as tmp:
        staging = Path(tmp)
        path = staging / "embeddings.npy"
        np.save(path, z, allow_pickle=False)
        info = {
            "shape": list(z.shape),
            "dtype": str(z.dtype),
            "sha256": hashlib.sha256(z).hexdigest(),
            "embeddings_sha256": _digest(path),
            "ordered_rgb_sha256": ordered,
            "source_sha256": SOURCE_SHA256,
            "checkpoint_sha256": data.CHECKPOINT_SHA256,
            "training_seed": 43,
            "experiment": "A0",
            "epoch": 77,
            "sampling_seed": SEED,
            "eligible_ids": eligible,
            "excluded_ids": CLASSES - eligible,
            "sampled_ids": PEOPLE,
            "identities_rejected_for_duplicates": exhausted,
            "duplicates_in_rejected_identities": rejected_duplicates,
            "views_per_id": VIEWS,
            "unique_images": len(z) * VIEWS,
            "duplicate_images_replaced": skipped,
            "affected_ids": affected,
            "selection": "Random eligible identity order, then per-identity random permutations. "
            "On decoded RGB duplicates, try the next record of the same identity. "
            "Fill exhausted slots in place from the next unused identity in permutation order.",
            "device": device,
            "batch_size": 128,
            "python": platform.python_version(),
            "torch": str(torch.__version__),
            "numpy": np.__version__,
            "pillow": Image.__version__,
        }
        if device == "cuda":
            info.update(cudnn_tf32=True, matmul_tf32=False, gpu=torch.cuda.get_device_name())
        write_json(staging / "metadata.json", info)
        staging.rename(output)
    print(f"Saved private embeddings. Replaced {skipped} duplicates across {affected} identities.")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--folder", type=Path, default=Path("data/ms1mv2"))
    p.add_argument(
        "--model-path", type=Path, default=Path("runs/face-positive77-v1/A0/seed-43/last.pt")
    )
    p.add_argument("--output", type=Path, default=Path("runs/face-distance-v1/real_data"))
    p.add_argument("--device", choices=("cpu", "cuda"), default="cuda")
    torch.set_num_threads(2)
    prepare(**vars(p.parse_args()))
