"""Prepare a held-out DigiFace panel with all five views of each drawn identity."""

import argparse
import hashlib
import io
import json
import random
import re
import zipfile
from pathlib import Path
from tempfile import TemporaryDirectory

from PIL import Image

from ..data import SIZE, _Folder
from . import image_panel
from .prepare_eval import pilot_inventory

ARCHIVE = "subjects_100000-133332_5_imgs.zip"
ARCHIVE_SIZE = 3_399_664_847
SUBJECTS = range(100000, 133333)
SEED = 2030
PER_SPLIT = 2000
VIEWS = 5


def _subjects():
    subjects = list(SUBJECTS)
    random.Random(SEED).shuffle(subjects)
    return {
        "val": sorted(subjects[:PER_SPLIT]),
        "test": sorted(subjects[PER_SPLIT : 2 * PER_SPLIT]),
    }


def _verify_archive(source: zipfile.ZipFile):
    files = {f"{s}/{i}.png" for s in SUBJECTS for i in range(VIEWS)}
    directories = {f"{s}/" for s in SUBJECTS}
    for entry in source.infolist():
        allowed = directories if entry.is_dir() else files
        if entry.orig_filename != entry.filename or entry.filename not in allowed:
            raise ValueError("Unexpected or duplicate archive member")
        allowed.remove(entry.filename)
    if files:
        raise ValueError(f"Missing {len(files)} DigiFace images")
    if source.testzip() is not None:
        raise ValueError("Archive CRC check failed")


def _inventory(pilot: Path, primary: Path):
    ids, pixels = pilot_inventory(pilot)
    for data in image_panel.load_panel(primary).values():
        expected = len(ids) + image_panel.PER_SPLIT, len(pixels) + len(data)
        ids.update(path.parent.name for path in data.paths)
        pixels.update(hashlib.sha256(rgb.tobytes()).digest() for rgb in data.cache)
        if (len(ids), len(pixels)) != expected:
            raise ValueError("Duplicate identity or RGB pixels in reference panels")
    return ids, pixels


def _manifest(sha256: str) -> dict:
    if not isinstance(sha256, str) or not re.fullmatch("[0-9a-f]{64}", sha256):
        raise ValueError("Expected a SHA-256 digest")
    return {
        "archive": ARCHIVE,
        "archive_bytes": ARCHIVE_SIZE,
        "archive_images": len(SUBJECTS) * VIEWS,
        "sha256": sha256,
        "crc_verified": True,
        "seed": SEED,
        "sampling": "all five image indices per selected identity",
        "pilot_identities_checked": 2000,
        "pilot_images_checked": 50800,
        "primary_identities_checked": 2 * image_panel.PER_SPLIT,
        "primary_images_checked": 2 * image_panel.PER_SPLIT * image_panel.VIEWS,
        "identity_overlap": 0,
        "decoded_rgb_overlap": 0,
        "duplicates_skipped": 0,
    }


def _split(root, name, subjects, ids, pixels, *, cache):
    offset = 0 if name == "val" else PER_SPLIT
    folder = root / name
    data = _Folder(folder, offset, False, False, ids, pixels, cache_rgb=cache)
    if data.paths != [
        folder / str(s) / f"{i}.png" for s in subjects for i in range(VIEWS)
    ]:
        raise ValueError(f"Unexpected {name} subjects or image indices")
    record = {
        "first_id": offset,
        "identities": PER_SPLIT,
        "images_per_identity": VIEWS,
        "images": len(data),
        "fingerprint": data.fingerprint,
    }
    return data, record


def load_panel(root: Path) -> dict[str, _Folder]:
    """Recheck the draw and all stored pixels against the preparation manifest."""
    root = Path(root)
    manifest = json.loads((root / "manifest.json").read_text(encoding="utf-8"))
    if not isinstance(manifest, dict):
        raise TypeError("Invalid panel manifest")
    splits = manifest.pop("splits", None)
    subjects = _subjects()
    if (
        manifest != _manifest(manifest.get("sha256"))
        or not isinstance(splits, dict)
        or splits.keys() != subjects.keys()
    ):
        raise ValueError("Unexpected panel manifest")
    ids, pixels, panel = set(), set(), {}
    for name, group in subjects.items():
        panel[name], record = _split(root, name, group, ids, pixels, cache=True)
        if splits[name] != record:
            raise ValueError(f"Panel {name} fingerprint or metadata mismatch")
    return panel


def _extract(source: zipfile.ZipFile, folder: Path, subjects):
    for subject in subjects:
        dest = folder / str(subject)
        dest.mkdir(parents=True)
        for i in range(VIEWS):
            raw = source.read(f"{subject}/{i}.png")
            with Image.open(io.BytesIO(raw)) as image:
                if image.format != "PNG" or image.size != (SIZE, SIZE):
                    raise ValueError("Expected 112x112 DigiFace PNGs")
            (dest / f"{i}.png").write_bytes(raw)


def prepare(archive: Path, pilot: Path, primary: Path, out: Path, sha256: str) -> dict:
    if out.exists():
        raise FileExistsError(out)
    if archive.name != ARCHIVE or archive.stat().st_size != ARCHIVE_SIZE:
        raise ValueError("Unexpected DigiFace archive name or size")
    manifest = _manifest(sha256)
    with archive.open("rb") as stream:
        if hashlib.file_digest(stream, "sha256").hexdigest() != sha256:
            raise ValueError("Archive SHA-256 mismatch")
        stream.seek(0)
        with zipfile.ZipFile(stream) as source:
            _verify_archive(source)
            ids, pixels = _inventory(pilot, primary)
            out.parent.mkdir(parents=True, exist_ok=True)
            with TemporaryDirectory(dir=out.parent, prefix=out.name + "-") as temp:
                stage = Path(temp)
                manifest["splits"] = {}
                for name, group in _subjects().items():
                    _extract(source, stage / name, group)
                    _, record = _split(stage, name, group, ids, pixels, cache=False)
                    manifest["splits"][name] = record
                (stage / "manifest.json").write_text(
                    json.dumps(manifest, indent=2) + "\n", encoding="utf-8"
                )
                stage.rename(out)
    return manifest


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", nargs="?", choices=["prepare"], default="prepare")
    for name in ("archive", "pilot", "primary", "out"):
        parser.add_argument("--" + name, type=Path, required=True)
    parser.add_argument("--sha256", required=True)
    args = parser.parse_args()
    result = prepare(args.archive, args.pilot, args.primary, args.out, args.sha256)
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
