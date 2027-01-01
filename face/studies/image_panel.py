"""Prepare the independent DigiFace part-4 validation and test panel."""

import argparse
import hashlib
import json
import random
import re
import zipfile
from collections import Counter
from pathlib import Path
from tempfile import TemporaryDirectory

from ..data import _Folder
from ..prepare_digiface import _extract_subject
from .prepare_eval import pilot_inventory

ARCHIVE = "subjects_6000-7999_72_imgs.zip"
SEED = 2029
PER_SPLIT = 1000
VIEWS = 10


def _subjects():
    subjects = list(range(6000, 6000 + 2 * PER_SPLIT))
    random.Random(SEED).shuffle(subjects)
    return {"val": sorted(subjects[:PER_SPLIT]), "test": sorted(subjects[PER_SPLIT:])}


def _verify_archive(source: zipfile.ZipFile) -> None:
    # A set of names alone would silently accept duplicate central-directory entries.
    subjects = range(6000, 6000 + 2 * PER_SPLIT)
    remaining = {f"{subject}/{i}.png" for subject in subjects for i in range(72)}
    directories = {f"{subject}/" for subject in subjects}
    for entry in source.infolist():
        allowed = directories if entry.is_dir() else remaining
        if entry.orig_filename != entry.filename or entry.filename not in allowed:
            raise ValueError(
                f"Unexpected or duplicate archive member: {entry.filename!r}"
            )
        allowed.remove(entry.filename)
    if remaining:
        raise ValueError(f"Missing {len(remaining)} DigiFace images")
    bad = source.testzip()
    if bad is not None:
        raise ValueError(f"Archive CRC check failed: {bad}")


def _manifest(size: int, sha256: str) -> dict:
    return {
        "archive": ARCHIVE,
        "archive_bytes": size,
        "sha256": sha256,
        "archive_images": 2 * PER_SPLIT * 72,
        "crc_verified": True,
        "seed": SEED,
        "sampling": "balanced across four consecutive blocks of 18 image indices",
        "pilot_identities_checked": 2000,
        "pilot_images_checked": 50800,
        "identity_overlap": 0,
        "decoded_rgb_overlap": 0,
        "duplicates_skipped": 0,
    }


def _verified_split(root, name, subjects, ids, pixels, *, cache):
    offset = 0 if name == "val" else PER_SPLIT
    data = _Folder(root / name, offset, False, False, ids, pixels, cache_rgb=cache)
    if data.labels != [
        label for label in range(offset, offset + PER_SPLIT) for _ in range(VIEWS)
    ]:
        raise ValueError(f"Unexpected {name} identity or image count")
    for i, subject in enumerate(subjects):
        paths = data.paths[i * VIEWS : (i + 1) * VIEWS]
        if any(path.parent.name != str(subject) for path in paths):
            raise ValueError(f"Unexpected {name} subject assignment")
        blocks = Counter(int(path.stem) // 18 for path in paths)
        if set(blocks) != set(range(4)) or sorted(blocks.values()) != [2, 2, 3, 3]:
            raise ValueError(f"Unbalanced {name} image blocks")
    return data


def _record(data: _Folder) -> dict:
    return {
        "first_id": data.labels[0],
        "identities": PER_SPLIT,
        "images_per_identity": VIEWS,
        "images": len(data),
        "fingerprint": data.fingerprint,
    }


def load_panel(root: Path) -> dict[str, _Folder]:
    """Recheck assignments and decoded pixels. The archive digest is recorded, not pinned."""
    root = Path(root)
    manifest = json.loads((root / "manifest.json").read_text(encoding="utf-8"))
    if not isinstance(manifest, dict):
        raise TypeError("Invalid panel manifest")
    splits = manifest.pop("splits", None)
    size, sha = manifest.get("archive_bytes"), manifest.get("sha256")
    subjects = _subjects()
    if (
        type(size) is not int
        or size <= 0
        or not isinstance(sha, str)
        or not re.fullmatch("[0-9a-f]{64}", sha)
        or manifest != _manifest(size, sha)
        or not isinstance(splits, dict)
        or splits.keys() != subjects.keys()
    ):
        raise ValueError("Unexpected panel manifest")
    ids, pixels = set(), set()
    panel = {}
    for name, group in subjects.items():
        data = _verified_split(root, name, group, ids, pixels, cache=True)
        if splits[name] != _record(data):
            raise ValueError(f"Panel {name} fingerprint or split metadata mismatch")
        panel[name] = data
    return panel


def prepare(archive: Path, pilot: Path, out: Path) -> dict:
    if out.exists():
        raise FileExistsError(out)
    if archive.name != ARCHIVE:
        raise ValueError(f"Expected {ARCHIVE}")
    with archive.open("rb") as stream:
        sha = hashlib.file_digest(stream, "sha256").hexdigest()
        stream.seek(0)
        with zipfile.ZipFile(stream) as source:
            _verify_archive(source)
            manifest = _manifest(archive.stat().st_size, sha)
            ids, pixels = pilot_inventory(pilot)
            extracted = set(pixels)
            out.parent.mkdir(parents=True, exist_ok=True)
            with TemporaryDirectory(dir=out.parent, prefix=out.name + "-") as temp:
                staging = Path(temp)
                manifest["splits"] = {}
                for name, subjects in _subjects().items():
                    for subject in subjects:
                        dest = staging / name / str(subject)
                        if _extract_subject(
                            source, dest, subject, VIEWS, SEED, extracted
                        ):
                            raise ValueError(
                                "Duplicate decoded image in the part-4 draw"
                            )
                    data = _verified_split(
                        staging, name, subjects, ids, pixels, cache=False
                    )
                    manifest["splits"][name] = _record(data)
                if extracted != pixels:
                    raise ValueError("Stored panel pixels differ from the archive")
                (staging / "manifest.json").write_text(
                    json.dumps(manifest, indent=2) + "\n", encoding="utf-8"
                )
                staging.rename(out)
    return manifest


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--archive", type=Path, required=True)
    parser.add_argument("--pilot", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    print(json.dumps(prepare(args.archive, args.pilot, args.out), indent=2))


if __name__ == "__main__":
    main()
