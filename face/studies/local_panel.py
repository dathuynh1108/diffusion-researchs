"""Prepare the private test-only MS1MV2 holdout. No fitting or recognition scoring."""

import hashlib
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
from . import motion_data as motion
from .positive_eval import _digest
from .score import read, require

OUTPUT = Path("runs/face-local-v1/holdout")
START = 8000
PEOPLE = 4000
RESERVE = 480
VIEWS = 16
PRIOR_RGB = (
    "5cf215ecb744c45f3af027f883f523f99a7fd7417d5050dfbb7a4be6a7368f10",
    "5f6069d528875a40a9c6e0067b79f430b766d70a74a96bf9a3c9c9df37820e19",
)


def records(folder=Path("data/ms1mv2"), *, start=START):
    """One sequential read of selected records from all prior panels and the new draw."""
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
        eligible, draw = motion.selection(
            table, start=motion.START, count=start - motion.START + PEOPLE, reserve=RESERVE
        )
        return eligible, draw, source._compressed(z, offsets, draw)


def partition(draw):
    width = motion.PEOPLE + motion.RESERVE
    require(motion.START + 2 * width == START, "Prior permutation changed")
    require(len(draw) == 2 * width + PEOPLE + RESERVE, "Incomplete holdout draw")
    require(len({s for s, _ in draw}) == len(draw), "Repeated label across panels")
    return (draw[:width], draw[width : 2 * width]), draw[2 * width :]


def prior_inventory(previous, compressed):
    hashes = set()
    for group, expected in zip(previous, PRIOR_RGB, strict=True):
        original, _ = motion.panel(group, compressed)
        require(hashlib.sha256(original).hexdigest() == expected, "Prior panel mismatch")
        hashes.update(hashlib.sha256(im).digest() for row in original for im in row)
        del original
    require(len(hashes) == 2 * motion.PEOPLE * VIEWS, "Invalid prior RGB inventory")
    print("Verified both prior RGB panels", flush=True)
    return hashes


class Inventory:
    """Membership and update interface for motion.unique. Keep prior and test sets separate."""

    def __init__(self, prior):
        self.prior = prior
        self.accepted = set()
        self.prior_skips = 0

    def __contains__(self, digest):
        if digest in self.prior:
            self.prior_skips += 1
            return True
        return digest in self.accepted

    def update(self, pending):
        self.accepted.update(pending)


def holdout(draw, compressed, prior):
    """Replacements never borrow a candidate from the next primary slot or an earlier draw."""
    require(len(draw) == PEOPLE + RESERVE, "Wrong test draw length")
    pixels = np.empty((PEOPLE, VIEWS, 112, 112, 3), dtype=np.uint8)
    inventory = Inventory(prior)
    skipped = Counter(exact=0, near=0, flat=0, exhausted=0)
    reserve = iter(draw[PEOPLE:])
    for i, (_, keys) in enumerate(draw[:PEOPLE]):
        while True:
            row, failures = motion.unique(keys, compressed, inventory, count=VIEWS)
            skipped.update(failures)
            if row is not None:
                pixels[i] = row
                break
            skipped["exhausted"] += 1
            extra = next(reserve, None)
            require(extra is not None, "Holdout reserve exhausted")
            keys = extra[1]
    actual = {hashlib.sha256(im).digest() for row in pixels for im in row}
    require(len(actual) == PEOPLE * VIEWS and actual == inventory.accepted, "RGB count mismatch")
    require(actual.isdisjoint(prior), "Shared RGB across development and test")
    return pixels, dict(skipped), inventory.prior_skips


def provenance():
    return {
        "role": "test_only",
        "source_sha256": source.SOURCE_SHA256,
        "checkpoint_sha256": motion.CHECKPOINT_SHA256,
        "mbf_weights_sha256": motion.pose_data.MBF,
        "buffalo_sc_sha256": motion.pose_fei.BUFFALO,
        "sampling_seed": 7301,
        "permutation_range": [START, START + PEOPLE],
        "reserve_range": [START + PEOPLE, START + PEOPLE + RESERVE],
        "sampled_ids": PEOPLE,
        "views_per_id": VIEWS,
        "unique_images": PEOPLE * VIEWS,
        "prior_ordered_rgb_sha256": list(PRIOR_RGB),
        "cross_panel_exact_rgb_overlap": 0,
    }


def prepare(raw):
    if OUTPUT.exists():
        raise FileExistsError(OUTPUT)
    eligible, draw, compressed = raw
    previous, test = partition(draw)
    prior = prior_inventory(previous, compressed)
    encode_panel(eligible, test, compressed, prior, OUTPUT, provenance())


def encode_panel(eligible, test, compressed, prior, output, expected):
    """Screen, encode and verify one new panel, then atomically expose its cache."""
    if output.exists():
        raise FileExistsError(output)
    torch.set_num_threads(1)
    pixels, skipped, prior_skips = holdout(test, compressed, prior)
    compressed.clear()
    print("Verified separate holdout. Rejected prior RGB matches:", prior_skips, flush=True)
    images = pixels.reshape(-1, 112, 112, 3)
    model, version = motion.pose_data.mbf_net()
    with ThreadPoolExecutor(1) as pool:
        detection = pool.submit(motion.geometry, pixels, 2)
        a0 = motion.pose_data.encode(images, motion.pose_fei_local.frozen_model(), "cuda")
        print("Encoded frozen A0", flush=True)
        mbf = motion.mbf_features(images, model)
        scores = detection.result()
    ok = scores[..., 0] >= motion.MIN_SCORE
    meta = {
        **expected,
        "ordered_rgb_sha256": hashlib.sha256(pixels).hexdigest(),
        "eligible_ids": eligible,
        "skipped": skipped,
        "prior_exact_skips_included_in_exact": prior_skips,
        "selection": "Eligible labels have >=20 images. Fill incomplete rows in place using "
        "the next test reserve. Exclude exact decoded RGB from all previous panels and "
        "the current draw. Within each row exclude flat or NCC >0.95 grayscale 16x16 views.",
        "geometry": "SCRFD-500M score >=0.5 and signed offset in eye distances. "
        "Centered RGB on 160x160 black. Both values zero on failure.",
        "accepted": int(ok.sum()),
        "failed": int((~ok).sum()),
        "a0": "A0_frozen epoch 77 seed 43 CUDA batch 128",
        "mbf": "w600k_mbf CPU batch 16",
        "versions": {
            "torch": str(torch.__version__),
            "numpy": np.__version__,
            "pillow": Image.__version__,
            "onnxruntime": version,
        },
    }
    output.parent.mkdir(exist_ok=True, parents=True)
    with TemporaryDirectory(dir=output.parent) as tmp:
        folder = Path(tmp)
        for name, x in (("geometry", scores), ("mbf", mbf), ("a0", a0)):
            x = x.reshape(PEOPLE, VIEWS, -1)
            meta[name + "_sha256"] = hashlib.sha256(x).hexdigest()
            np.save(folder / (name + ".npy"), x, allow_pickle=False)
        write_json(folder / "metadata.json", meta)
        read_cache(folder, expected)
        folder.rename(output)
    print("Holdout cache verified", flush=True)


def load(root=OUTPUT):
    """Same ordered halves as motion_templates.load, with no view filtering or ranking."""
    return read_cache(root, provenance())


def read_cache(root, expected):
    meta = read(root / "metadata.json")
    require(all(meta.get(k) == v for k, v in expected.items()), "Wrong holdout provenance")
    arrays = {}
    for name, size in (("geometry", 2), ("mbf", 512), ("a0", 512)):
        x = np.load(root / (name + ".npy"), allow_pickle=False)
        require(
            x.shape == (PEOPLE, VIEWS, size)
            and x.dtype == np.float32
            and x.flags.c_contiguous
            and np.isfinite(x).all()
            and hashlib.sha256(x).hexdigest() == meta[name + "_sha256"],
            "Unexpected holdout array " + name,
        )
        if size == 512:
            require(np.allclose(np.linalg.norm(x, axis=2), 1, atol=1e-5), "Wrong norms")
        else:
            ok = x[..., 0] >= motion.MIN_SCORE
            require(
                ok.any()
                and (x[..., 0] <= 1).all()
                and (x[~ok] == 0).all()
                and ok.sum() == meta["accepted"]
                and (~ok).sum() == meta["failed"],
                "Invalid detector mask",
            )
        arrays[name] = x.reshape(PEOPLE, 2, VIEWS // 2, size)
    return meta, arrays.pop("geometry").astype(float), arrays


if __name__ == "__main__":
    if OUTPUT.exists():
        raise FileExistsError(OUTPUT)
    prepare(records())
