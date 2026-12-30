"""Reproduce the fresh DigiFace calibration and test splits for the frozen study."""

import argparse
import hashlib
import json
import random
import zipfile
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from tempfile import TemporaryDirectory

from ..data import IMAGE_TYPES, _Folder, _read_rgb
from ..prepare_digiface import _extract_subject

ARCHIVE = "subjects_2000-3999_72_imgs.zip"
SIZE = 2_936_098_225
SHA256 = "0e0edb4f8ff7ddeced29aa3e1e734c62cc097b7a1f63eacbac09aa75f3fba989"
SEED = 2027
OFFSETS = {"val": 1400, "test": 1900}
PILOT_FINGERPRINTS = {
    "train": "08c9a6ab5a4005bfecf6afed34a52eaa5536d8501610eca84e9841cb33b7e732",
    "val": "1bd773c2949571fd5cf6fefc933f574c2f4e251a2f13df3ab7c2c2acb3ea7a9f",
    "test": "0e059739bc11b566be777389774266e834fa43f4c63df4338aed949d64491e19",
}
FRESH_FINGERPRINTS = {
    "val": "e065910b4da7f1f8b39301f90b1c01cb82237817960ab3e92a88fd6d53d3a2a9",
    "test": "b5385fe1faccb694f7b2b2de673ac451a7fe72b70c52352982659038f4d8a32e",
}


def _subject_pixels(directory):
    paths = sorted(p for p in directory.iterdir() if p.suffix.lower() in IMAGE_TYPES)
    return [(p, hashlib.sha256(_read_rgb(p, False).tobytes()).digest()) for p in paths]


def pilot_inventory(pilot: Path):
    """Recompute each pilot fingerprint in the same order as face.data._Folder."""
    manifest = json.loads((pilot / "manifest.json").read_text(encoding="utf-8"))
    if manifest["seed"] != 2026:
        raise ValueError("Expected the seed-2026 pilot")
    ids, pixels = set(), set()
    with ThreadPoolExecutor(max_workers=6) as pool:
        for name, offset in (("train", 0), ("val", 1400), ("test", 1700)):
            split = pilot / name
            original = manifest["splits"][name]
            if original["fingerprint"] != PILOT_FINGERPRINTS[name]:
                raise ValueError(f"Unexpected original pilot split: {name}")
            directories = sorted(d for d in split.iterdir() if d.is_dir())
            digest = hashlib.sha256(f"aligned-v1:{offset}:{name == 'train'}:False".encode())
            if len(directories) != original["identities"]:
                raise ValueError(f"Pilot identity count changed in {name}")
            for directory, images in zip(
                directories, pool.map(_subject_pixels, directories), strict=True
            ):
                if directory.name in ids or len(images) != original["images_per_identity"]:
                    raise ValueError(f"Invalid pilot identity or image count in {name}")
                ids.add(directory.name)
                for path, content in images:
                    if content in pixels:
                        raise ValueError("Duplicate pilot RGB pixels")
                    pixels.add(content)
                    digest.update(path.relative_to(split).as_posix().encode() + b"\0" + content)
            if digest.hexdigest() != original["fingerprint"]:
                raise ValueError(f"Original pilot fingerprint mismatch in {name}")
            print(f"Verified pilot {name} against original fingerprint", flush=True)
    if len(ids) != 2000 or len(pixels) != 50800:
        raise ValueError("Incomplete pilot inventory")
    return ids, pixels


def prepare(source: Path, pilot: Path, output: Path) -> dict:
    if output.exists():
        raise FileExistsError(output)
    archive = source / "archives" / ARCHIVE
    if archive.stat().st_size != SIZE:
        raise ValueError("DigiFace part 2 size mismatch")
    with archive.open("rb") as f:
        if hashlib.file_digest(f, "sha256").hexdigest() != SHA256:
            raise ValueError("DigiFace part 2 SHA-256 mismatch")
    ids, pixels = pilot_inventory(pilot)
    subjects = list(range(2000, 4000))
    random.Random(SEED).shuffle(subjects)
    manifest = {
        "archive": archive.name,
        "archive_bytes": SIZE,
        "sha256": SHA256,
        "seed": SEED,
        "sampling": "balanced across four consecutive blocks of 18 image indices",
        "pilot_identities_checked": len(ids),
        "pilot_images_checked": len(pixels),
        "duplicates_skipped": 0,
        "splits": {},
    }
    extraction_hashes = set(pixels)
    output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=output.parent, prefix=output.name + "-") as temp:
        staging = Path(temp)
        with zipfile.ZipFile(archive) as z:
            for order, (name, first_id) in enumerate(OFFSETS.items()):
                for subject in sorted(subjects[order * 500 : (order + 1) * 500]):
                    manifest["duplicates_skipped"] += _extract_subject(
                        z, staging / name / str(subject), subject, 10, SEED, extraction_hashes
                    )
                # Recheck the stored PNGs against the pilot and every earlier split.
                dataset = _Folder(staging / name, first_id, False, False, ids, pixels)
                if dataset.fingerprint != FRESH_FINGERPRINTS[name]:
                    raise ValueError(f"Unexpected fresh {name} fingerprint")
                counts = Counter(dataset.labels)
                if set(counts) != set(range(first_id, first_id + 500)) or set(counts.values()) != {
                    10
                }:
                    raise ValueError(f"Incorrect identity or view counts in {name}")
                manifest["splits"][name] = {
                    "first_id": first_id,
                    "identities": len(counts),
                    "images_per_identity": 10,
                    "images": len(dataset),
                    "bytes": sum(p.stat().st_size for p in dataset.paths),
                    "fingerprint": dataset.fingerprint,
                }
                print(f"Verified new {name}", flush=True)
        if len(ids) != 3000 or len(pixels) != 60800 or pixels != extraction_hashes:
            raise ValueError("Incorrect combined inventory")
        manifest["identity_overlap"] = 0
        manifest["decoded_rgb_overlap"] = 0
        (staging / "manifest.json").write_text(
            json.dumps(manifest, indent=2) + "\n", encoding="utf-8"
        )
        staging.rename(output)
    return manifest


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--source",
        type=Path,
        default=Path("data/digiface1m"),
        help="DigiFace directory containing archives/",
    )
    parser.add_argument(
        "--pilot",
        type=Path,
        default=Path("data/face-pilot-v1"),
        help="Original output of python -m face.prepare_digiface",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("data/face-long-eval-v1"),
        help="New output directory for calibration and test",
    )
    args = parser.parse_args()
    print(json.dumps(prepare(args.source, args.pilot, args.output), indent=2))


if __name__ == "__main__":
    main()
