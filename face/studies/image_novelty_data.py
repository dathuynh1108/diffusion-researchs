"""Draw paired pilot photos, unused views of the same owners and pilot val owners."""

import hashlib
import io
import random
import zipfile
from pathlib import Path

import numpy as np
from PIL import Image

from ..data import SIZE, _read_rgb
from ..prepare_digiface import ARCHIVE_SHA256, ARCHIVE_SIZE, SPLITS
from .prepare_eval import pilot_inventory

SEED = 7814
OWNERS = 288


def _subjects(pilot: Path, ids: set[str], train_offset=0):
    rng = random.Random(SEED)
    selected = {}
    for name in ("train", "val"):
        owners = sorted(int(p.name) for p in (pilot / name).iterdir() if p.is_dir())
        if len(owners) != SPLITS[name][0] or not {str(i) for i in owners} <= ids:
            raise ValueError("Unexpected pilot identities")
        rng.shuffle(owners)
        start = train_offset if name == "train" else 0
        if start < 0 or start + OWNERS > len(owners):
            raise ValueError("Unavailable owner block")
        selected[name] = owners[start : start + OWNERS]
    return selected


def _unused(source: zipfile.ZipFile, subject: int, slot: int) -> np.ndarray:
    with Image.open(io.BytesIO(source.read(f"{subject}/{slot}.png"))) as image:
        if image.format != "PNG" or image.size != (SIZE, SIZE):
            raise ValueError("Expected 112x112 DigiFace PNGs")
        return np.asarray(image.convert("RGB"))


def _draw(source, directory, key, pixels, output) -> int:
    subject = int(directory.name)
    used = {int(p.stem) for p in directory.glob("*.png")}
    slots = set(range(72))
    split = "val" if key == "identity" else "train"
    if len(used) != SPLITS[split][1] or not used <= slots:
        raise ValueError("Unexpected pilot image indices")
    pool = sorted(slots - used if key == "photo" else used)
    skipped = 0
    for block in range(4):
        candidates = [i for i in pool if i // 18 == block]
        random.Random(f"{SEED}:{subject}:{key}:{block}").shuffle(candidates)
        taken = 0
        for slot in candidates:
            if key == "photo":
                rgb = _unused(source, subject, slot)
                digest = hashlib.sha256(rgb).digest()
                if digest in pixels:
                    skipped += 1
                    continue
                pixels.add(digest)
            else:
                rgb = _read_rgb(directory / f"{slot}.png", False)
            output[2 * block + taken] = rgb
            taken += 1
            if taken == 2:
                break
        if taken != 2:
            raise ValueError("Fewer than two distinct images available in a block")
    return skipped


def build(archive: Path, pilot: Path, *, train_offset=0) -> dict[str, np.ndarray]:
    """Return uint8 RGB [288, 8, 112, 112, 3] per group, in shuffled owner order."""
    with archive.open("rb") as stream:
        if (
            archive.stat().st_size != ARCHIVE_SIZE
            or hashlib.file_digest(stream, "sha256").hexdigest() != ARCHIVE_SHA256
        ):
            raise ValueError("DigiFace part 1 size or SHA-256 mismatch")
        ids, pixels = pilot_inventory(pilot)
        groups = _subjects(pilot, ids, train_offset)
        arrays = {}
        skipped = 0
        stream.seek(0)
        with zipfile.ZipFile(stream) as source:
            for key, split in (
                ("seen", "train"),
                ("photo", "train"),
                ("identity", "val"),
            ):
                output = np.empty((OWNERS, 8, SIZE, SIZE, 3), dtype=np.uint8)
                for row, subject in enumerate(groups[split]):
                    directory = pilot / split / str(subject)
                    skipped += _draw(source, directory, key, pixels, output[row])
                arrays[key] = output
    print(f"photo_duplicates_skipped={skipped}", flush=True)
    return arrays
