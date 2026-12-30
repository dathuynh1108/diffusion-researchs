"""Create an identity-disjoint pilot from a local copy of DigiFace-1M part 1."""

import argparse
import hashlib
import io
import json
import random
import zipfile
from collections import Counter
from pathlib import Path
from tempfile import TemporaryDirectory

from PIL import Image

ARCHIVE = "subjects_0-1999_72_imgs.zip"
# Pin the exact Microsoft archive used for the pilot. The digest was computed
# locally after downloading the file and checking every entry's CRC.
ARCHIVE_SIZE = 2_938_553_163
ARCHIVE_SHA256 = "29c5347f2287637c646eee7a760cbc392763ecd804e7bb5a9ba6d557fa94f9b3"
SPLITS = {"train": (1400, 32), "val": (300, 10), "test": (300, 10)}


def _extract_subject(source, dest, subject, count, seed, seen):
    """Balance samples over four contiguous blocks of 18 source image indices."""
    dest.mkdir(parents=True)
    rng = random.Random(f"{seed}:{subject}")
    blocks = list(range(4))
    rng.shuffle(blocks)
    duplicates = 0
    for position, block in enumerate(blocks):
        needed = count // 4 + int(position < count % 4)
        indices = list(range(block * 18, (block + 1) * 18))
        rng.shuffle(indices)
        for index in indices:
            raw = source.read(f"{subject}/{index}.png")
            with Image.open(io.BytesIO(raw)) as image:
                if image.size != (112, 112) or image.format != "PNG":
                    raise ValueError("Expected 112x112 DigiFace PNGs")
                digest = hashlib.sha256(image.convert("RGB").tobytes()).digest()
            if digest in seen:
                duplicates += 1
                continue
            seen.add(digest)
            (dest / f"{index}.png").write_bytes(raw)
            needed -= 1
            if needed == 0:
                break
        if needed:
            raise ValueError("Not enough distinct images in a source block")
    return duplicates


def prepare(source: Path, output: Path, seed: int) -> dict:
    if output.exists():
        raise FileExistsError(f"Select a new output directory: {output}")
    archive = source / "archives" / ARCHIVE
    if archive.stat().st_size != ARCHIVE_SIZE:
        raise ValueError("Archive size mismatch")
    with archive.open("rb") as f:
        if hashlib.file_digest(f, "sha256").hexdigest() != ARCHIVE_SHA256:
            raise ValueError("Archive SHA-256 mismatch")

    subjects = list(range(2000))
    random.Random(seed).shuffle(subjects)
    metadata = {
        "archive": ARCHIVE,
        "sha256": ARCHIVE_SHA256,
        "seed": seed,
        "sampling": "balanced across four consecutive blocks of 18 image indices",
        "duplicates_skipped": 0,
        "splits": {},
    }
    seen = set()
    offset = 0
    output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=output.parent, prefix=output.name + "-") as temp:
        staging = Path(temp)
        with zipfile.ZipFile(archive) as z:
            for split, (identities, views) in SPLITS.items():
                for subject in sorted(subjects[offset : offset + identities]):
                    metadata["duplicates_skipped"] += _extract_subject(
                        z, staging / split / str(subject), subject, views, seed, seen
                    )
                offset += identities
                print(f"Prepared {split}: {identities} identities x {views} images", flush=True)

        # Run exactly the same split and pixel checks as training and final evaluation.
        from .data import build_data

        cfg = {"kind": "folder", "root": str(staging), "flip": True, "resize": False}
        datasets = build_data(cfg, seed, validate_test=True)
        for name, dataset in datasets.items():
            identities, views = SPLITS[name]
            counts = Counter(dataset.labels)
            if len(counts) != identities or set(counts.values()) != {views}:
                raise ValueError(f"Unexpected split size: {name}")
            metadata["splits"][name] = {
                "identities": identities,
                "images_per_identity": views,
                "images": len(dataset),
                "fingerprint": dataset.fingerprint,
            }
        (staging / "manifest.json").write_text(
            json.dumps(metadata, indent=2) + "\n", encoding="utf-8"
        )
        staging.rename(output)
    return metadata


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, default=Path("data/digiface1m"))
    parser.add_argument("--output", type=Path, default=Path("data/face-pilot-v1"))
    parser.add_argument("--seed", type=int, default=2026)
    args = parser.parse_args()
    print(json.dumps(prepare(args.source, args.output, args.seed), indent=2))
