"""DigiFace part 5. Calibrate on prior subjects and test on the reserved 400."""

import argparse
import hashlib
import json
import random
import zipfile
from collections import Counter
from pathlib import Path
from tempfile import TemporaryDirectory

from ..data import _Folder
from ..prepare_digiface import _extract_subject
from . import image_five_panel, image_panel
from .connectivity_data import ARCHIVE_SHA256 as PRIMARY_SHA256
from .routing_data import ARCHIVE, SHA256

ARCHIVE_SIZE = 2_927_632_784
PRIMARY_SIZE = 2_940_940_004
PRIMARY_FINGERPRINTS = {
    "val": "bdf050784b293ac7b81f8f41f37770a76d82df89b654a819bf5e5f4ffa1e293c",
    "test": "478c9933e207c80c9dd2badf664ff2bee74360f3d278bee4165d192bd99b7a2c",
}
SEED = 7820
VIEWS = 10
VAL_POOL = range(8000, 9600)
TEST_POOL = range(9600, 10000)
SIZES = {"val": 1000, "test": 400}


def _subjects():
    pool = list(VAL_POOL)
    random.Random(SEED).shuffle(pool)
    return {"val": sorted(pool[: SIZES["val"]]), "test": list(TEST_POOL)}


def _inventory(pilot: Path, primary: Path):
    # Pin the exact original draw before recomputing its decoded RGB inventory.
    manifest = json.loads((primary / "manifest.json").read_text(encoding="utf-8"))
    if (
        manifest.get("archive_bytes") != PRIMARY_SIZE
        or manifest.get("sha256") != PRIMARY_SHA256
        or any(
            manifest["splits"][key]["fingerprint"] != digest
            for key, digest in PRIMARY_FINGERPRINTS.items()
        )
    ):
        raise ValueError("Expected the original part-4 panel")
    return image_five_panel._inventory(pilot, primary)


def _verify_archive(source: zipfile.ZipFile):
    subjects = [*VAL_POOL, *TEST_POOL]
    files = {f"{s}/{i}.png" for s in subjects for i in range(72)}
    directories = {f"{s}/" for s in subjects}
    for entry in source.infolist():
        allowed = directories if entry.is_dir() else files
        if entry.orig_filename != entry.filename or entry.filename not in allowed:
            raise ValueError("Unexpected or duplicate archive member")
        allowed.remove(entry.filename)
    if files:
        raise ValueError("Missing source images")
    if source.testzip() is not None:
        raise ValueError("Archive CRC check failed")


def _manifest():
    return {
        **image_panel._manifest(ARCHIVE_SIZE, SHA256),
        "archive": ARCHIVE,
        "archive_images": (len(VAL_POOL) + len(TEST_POOL)) * 72,
        "seed": SEED,
        "primary_identities_checked": 2 * image_panel.PER_SPLIT,
        "primary_images_checked": 2 * image_panel.PER_SPLIT * image_panel.VIEWS,
        "primary_fingerprints": PRIMARY_FINGERPRINTS,
    }


def _split(root, name, subjects, ids, pixels, *, cache):
    offset = 0 if name == "val" else SIZES["val"]
    count = SIZES[name]
    data = _Folder(root / name, offset, False, False, ids, pixels, cache_rgb=cache)
    if len(subjects) != count or data.labels != [
        i for i in range(offset, offset + count) for _ in range(VIEWS)
    ]:
        raise ValueError(f"Unexpected {name} identity or image count")
    for i, subject in enumerate(subjects):
        paths = data.paths[i * VIEWS : (i + 1) * VIEWS]
        if any(p.parent.name != str(subject) for p in paths):
            raise ValueError(f"Unexpected {name} subject assignment")
        blocks = Counter(int(p.stem) // 18 for p in paths)
        if set(blocks) != set(range(4)) or sorted(blocks.values()) != [2, 2, 3, 3]:
            raise ValueError(f"Unbalanced {name} image blocks")
    return data, {**image_panel._record(data), "identities": count}


def load_panel(root: Path) -> dict[str, _Folder]:
    """Validate the draw, labels, split sizes and decoded pixel fingerprints."""
    manifest = json.loads((root / "manifest.json").read_text(encoding="utf-8"))
    if not isinstance(manifest, dict):
        raise TypeError("Invalid panel manifest")
    splits = manifest.pop("splits", None)
    if (
        manifest != _manifest()
        or not isinstance(splits, dict)
        or splits.keys() != SIZES.keys()
    ):
        raise ValueError("Unexpected panel manifest")
    ids, pixels, data = set(), set(), {}
    for name, subjects in _subjects().items():
        data[name], record = _split(root, name, subjects, ids, pixels, cache=True)
        if splits[name] != record:
            raise ValueError(f"Panel {name} fingerprint or split metadata mismatch")
    return data


def prepare(archive: Path, pilot: Path, primary: Path, out: Path) -> dict:
    if out.exists():
        raise FileExistsError(out)
    if archive.name != ARCHIVE or archive.stat().st_size != ARCHIVE_SIZE:
        raise ValueError("Unexpected DigiFace archive name or size")
    with archive.open("rb") as stream:
        if hashlib.file_digest(stream, "sha256").hexdigest() != SHA256:
            raise ValueError("Archive SHA-256 mismatch")
        stream.seek(0)
        with zipfile.ZipFile(stream) as source:
            _verify_archive(source)
            ids, pixels = _inventory(pilot, primary)
            extracted = set(pixels)
            manifest = {**_manifest(), "splits": {}}
            out.parent.mkdir(parents=True, exist_ok=True)
            with TemporaryDirectory(dir=out.parent, prefix=out.name + "-") as temp:
                stage = Path(temp)
                for name, subjects in _subjects().items():
                    for subject in subjects:
                        dest = stage / name / str(subject)
                        if _extract_subject(
                            source, dest, subject, VIEWS, SEED, extracted
                        ):
                            raise ValueError(
                                "Duplicate decoded image in the part-5 draw"
                            )
                    _, record = _split(stage, name, subjects, ids, pixels, cache=False)
                    manifest["splits"][name] = record
                if extracted != pixels:
                    raise ValueError("Stored panel pixels differ from the archive")
                (stage / "manifest.json").write_text(
                    json.dumps(manifest, indent=2) + "\n", encoding="utf-8"
                )
                stage.rename(out)
    return manifest


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("archive", "pilot", "primary", "out"):
        parser.add_argument("--" + name, type=Path, required=True)
    print(json.dumps(prepare(**vars(parser.parse_args())), indent=2))


if __name__ == "__main__":
    main()
