"""Draw eight unused DigiFace views per training owner in image_fit_data row order."""

import hashlib
import random
import zipfile
from pathlib import Path

import numpy as np

from ..data import SIZE
from ..prepare_digiface import ARCHIVE_SHA256, ARCHIVE_SIZE, SPLITS
from . import image_novelty_data as novelty
from .prepare_eval import pilot_inventory

OWNERS, TRAIN_VIEWS = SPLITS["train"]
VIEWS = 8


def _draw(source, directory, pixels, output):
    subject = int(directory.name)
    slots = [int(p.stem) for p in directory.glob("*.png")]
    used = set(slots)
    if len(slots) != TRAIN_VIEWS or len(used) != TRAIN_VIEWS:
        raise ValueError("Expected 32 distinct training image indices")
    for block in range(4):
        pool = sorted(set(range(18 * block, 18 * (block + 1))) - used)
        if len(pool) != 10:
            raise ValueError("Expected eight training images per block")
        random.Random(f"{novelty.SEED}:{subject}:photo:{block}").shuffle(pool)
        # The earlier photo probes used the first two. Interleave the next two
        # in numeric order within each block, as for the original fit vectors.
        selected = sorted(pool[2:4])
        for slot in pool:
            # Check the entire complement, including the earlier probe candidates.
            # Never redraw on a collision, which could change the reserved slots.
            rgb = novelty._unused(source, subject, slot)
            digest = hashlib.sha256(rgb).digest()
            mirror = hashlib.sha256(np.ascontiguousarray(rgb[:, ::-1])).digest()
            if digest in pixels or mirror in pixels:
                raise ValueError("Duplicate or horizontally flipped RGB image")
            pixels.add(digest)
            if slot in selected:
                output[block + 4 * selected.index(slot)] = rgb


def build(archive: Path, pilot: Path) -> np.ndarray:
    """Return unflipped uint8 RGB [1400, 8, 112, 112, 3] in lexical owner order."""
    with archive.open("rb") as stream:
        if (
            archive.stat().st_size != ARCHIVE_SIZE
            or hashlib.file_digest(stream, "sha256").hexdigest() != ARCHIVE_SHA256
        ):
            raise ValueError("DigiFace part 1 size or SHA-256 mismatch")
        ids, pixels = pilot_inventory(pilot)
        owners = sorted(p for p in (pilot / "train").iterdir() if p.is_dir())
        if len(owners) != OWNERS or any(p.name not in ids for p in owners):
            raise ValueError("Unexpected training identities")
        output = np.empty((OWNERS, VIEWS, SIZE, SIZE, 3), dtype=np.uint8)
        stream.seek(0)
        with zipfile.ZipFile(stream) as source:
            for row, directory in enumerate(owners):
                _draw(source, directory, pixels, output[row])
    return output
