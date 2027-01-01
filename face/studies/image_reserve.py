"""Prepare the next two disjoint cohorts from the original DigiFace five-view draw."""

import argparse
import hashlib
import json
import random
import zipfile
from pathlib import Path
from tempfile import TemporaryDirectory

from ..data import _Folder
from . import image_five_panel as five

# Digest of the original five-view ZIP recorded in face/IMAGE_STATUS.md.
ARCHIVE_SHA256 = "998253e11e8c3cca20e92fd51a6b6a40dd6661344ee6c0a2e46a8586cd84f641"
PER_SPLIT = five.PER_SPLIT
VIEWS = five.VIEWS


def _ranges():
    return {
        "val": [2 * PER_SPLIT, 3 * PER_SPLIT],
        "test": [3 * PER_SPLIT, 4 * PER_SPLIT],
    }


def _subjects():
    subjects = list(five.SUBJECTS)
    if len(subjects) < 4 * PER_SPLIT:
        raise ValueError("Insufficient subjects for the reserve draw")
    random.Random(five.SEED).shuffle(subjects)
    return {name: sorted(subjects[lo:hi]) for name, (lo, hi) in _ranges().items()}


def _manifest():
    return {
        **five._manifest(ARCHIVE_SHA256),
        "subject_slices": _ranges(),
        "five_identities_checked": 2 * PER_SPLIT,
        "five_images_checked": 2 * PER_SPLIT * VIEWS,
    }


def _read_panel(root, groups, expected, ids, pixels, *, cache):
    """Check the original or reserve panel while extending one overlap inventory."""
    manifest = json.loads((root / "manifest.json").read_text(encoding="utf-8"))
    if not isinstance(manifest, dict):
        raise TypeError("Invalid five-view manifest")
    splits = manifest.pop("splits", None)
    if (
        manifest != expected
        or not isinstance(splits, dict)
        or splits.keys() != groups.keys()
    ):
        raise ValueError("Unexpected five-view manifest")
    panel = {}
    for name, group in groups.items():
        panel[name], record = five._split(root, name, group, ids, pixels, cache=cache)
        if splits[name] != record:
            raise ValueError(f"Panel {name} fingerprint or metadata mismatch")
    return panel


def load_panel(root: Path) -> dict[str, _Folder]:
    """Verify the reserve draw and cache its pixels for image_extract.publish."""
    return _read_panel(Path(root), _subjects(), _manifest(), set(), set(), cache=True)


def _inventory(pilot, primary, five_dir):
    ids, pixels = five._inventory(pilot, primary)
    _read_panel(
        five_dir,
        five._subjects(),
        five._manifest(ARCHIVE_SHA256),
        ids,
        pixels,
        cache=False,
    )
    return ids, pixels


def prepare(
    archive: Path, pilot: Path, primary: Path, five_dir: Path, out: Path
) -> dict:
    if out.exists():
        raise FileExistsError(out)
    if archive.name != five.ARCHIVE or archive.stat().st_size != five.ARCHIVE_SIZE:
        raise ValueError("Unexpected DigiFace archive name or size")
    with archive.open("rb") as stream:
        if hashlib.file_digest(stream, "sha256").hexdigest() != ARCHIVE_SHA256:
            raise ValueError("Archive SHA-256 mismatch")
        stream.seek(0)
        with zipfile.ZipFile(stream) as source:
            five._verify_archive(source)
            ids, pixels = _inventory(pilot, primary, five_dir)
            manifest = _manifest()
            manifest["splits"] = {}
            out.parent.mkdir(parents=True, exist_ok=True)
            with TemporaryDirectory(dir=out.parent, prefix=out.name + "-") as temp:
                stage = Path(temp)
                for name, group in _subjects().items():
                    five._extract(source, stage / name, group)
                    _, record = five._split(
                        stage, name, group, ids, pixels, cache=False
                    )
                    manifest["splits"][name] = record
                (stage / "manifest.json").write_text(
                    json.dumps(manifest, indent=2) + "\n", encoding="utf-8"
                )
                stage.rename(out)
    return manifest


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("archive", "pilot", "primary", "five-dir", "out"):
        parser.add_argument("--" + name, type=Path, required=True)
    print(json.dumps(prepare(**vars(parser.parse_args())), indent=2))


if __name__ == "__main__":
    main()
