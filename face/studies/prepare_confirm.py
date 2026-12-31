"""Build and verify the reserved DigiFace part-3 cohorts without scoring any model."""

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
from . import prepare_eval as prior

ARCHIVE = "subjects_4000-5999_72_imgs.zip"
SIZE = 2_936_895_527
SHA256 = "d5237cc674351b08f708b0393d7ddea6778c3200a17115eee5a2fbea41e498fa"
SEED = 2028
PER_SPLIT = 1000
VIEWS = 10
OFFSETS = {"val": 3000, "test": 4000}
CONFIRM_FINGERPRINTS = {
    "val": "19e54ee96a7594c179ea6d79b519e2d2d37ecedc0dae39057ac8e192724dd000",
    "test": "636f41cb69e5526c4d81657649344235bd7c01ac4670357cc6b49eabfaa45805",
}


def _subjects():
    subjects = list(range(4000, 4000 + 2 * PER_SPLIT))
    random.Random(SEED).shuffle(subjects)
    return {"val": sorted(subjects[:PER_SPLIT]), "test": sorted(subjects[PER_SPLIT:])}


def _manifest():
    return {
        "archive": ARCHIVE,
        "archive_bytes": SIZE,
        "sha256": SHA256,
        "seed": SEED,
        "sampling": "balanced across four consecutive blocks of 18 image indices",
        "pilot_identities_checked": 2000,
        "pilot_images_checked": 50800,
        "prior_eval_identities_checked": 1000,
        "prior_eval_images_checked": 10000,
        "identity_overlap": 0,
        "decoded_rgb_overlap": 0,
        "duplicates_skipped": 0,
        "splits": {
            name: {
                "first_id": offset,
                "identities": PER_SPLIT,
                "images_per_identity": VIEWS,
                "images": PER_SPLIT * VIEWS,
                "fingerprint": CONFIRM_FINGERPRINTS[name],
            }
            for name, offset in OFFSETS.items()
        },
    }


def _prior_inventory(pilot: Path, previous: Path):
    """Recompute all five prior split digests using a single duplicate inventory."""
    ids, pixels = prior.pilot_inventory(pilot)
    for name, offset in prior.OFFSETS.items():
        ds = _Folder(previous / name, offset, False, False, ids, pixels)
        if ds.fingerprint != prior.FRESH_FINGERPRINTS[name]:
            raise ValueError(f"Prior evaluation {name} fingerprint mismatch")
        print(f"Verified prior evaluation {name}", flush=True)
    if len(ids) != 3000 or len(pixels) != 60800:
        raise ValueError("Incomplete prior inventory")
    return ids, pixels


def _verified_split(data, name, subjects, ids, pixels, *, cache):
    offset = OFFSETS[name]
    ds = _Folder(data / name, offset, False, False, ids, pixels, cache_rgb=cache)
    if ds.fingerprint != CONFIRM_FINGERPRINTS[name]:
        raise ValueError(f"Confirmation {name} fingerprint mismatch")
    if ds.labels != [label for label in range(offset, offset + PER_SPLIT) for _ in range(VIEWS)]:
        raise ValueError(f"Unexpected confirmation {name} identity or view counts")
    for start, subject in enumerate(subjects):
        paths = ds.paths[start * VIEWS : (start + 1) * VIEWS]
        if any(path.parent.name != str(subject) for path in paths):
            raise ValueError(f"Wrong confirmation {name} subject assignment")
        blocks = Counter(int(path.stem) // 18 for path in paths)
        if set(blocks) != set(range(4)) or sorted(blocks.values()) != [2, 2, 3, 3]:
            raise ValueError(f"Unbalanced confirmation {name} blocks")
    return ds


def confirm_splits(data: Path) -> dict[str, _Folder]:
    """Load only the two pinned cohorts. Original training data need not be present."""
    if json.loads((data / "manifest.json").read_text(encoding="utf-8")) != _manifest():
        raise ValueError("Unexpected confirmation manifest")
    ids, pixels = set(), set()
    return {
        name: _verified_split(data, name, subjects, ids, pixels, cache=True)
        for name, subjects in _subjects().items()
    }


def prepare(source: Path, pilot: Path, previous: Path, output: Path) -> dict:
    if output.exists():
        raise FileExistsError(output)
    archive = source / "archives" / ARCHIVE
    if archive.stat().st_size != SIZE:
        raise ValueError("DigiFace part 3 size mismatch")
    with archive.open("rb") as stream:
        if hashlib.file_digest(stream, "sha256").hexdigest() != SHA256:
            raise ValueError("DigiFace part 3 SHA-256 mismatch")
    ids, pixels = _prior_inventory(pilot, previous)
    extracted = set(pixels)
    output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=output.parent, prefix=output.name + "-") as temp:
        staging = Path(temp)
        with zipfile.ZipFile(archive) as source_file:
            for name, subjects in _subjects().items():
                for subject in subjects:
                    dest = staging / name / str(subject)
                    skipped = _extract_subject(source_file, dest, subject, VIEWS, SEED, extracted)
                    if skipped:
                        raise ValueError("Duplicate decoded image in the pinned confirmation draw")
                _verified_split(staging, name, subjects, ids, pixels, cache=False)
                print(f"Verified confirmation {name} and overlap checks", flush=True)
        if pixels != extracted:
            raise ValueError("Stored confirmation pixels differ from the archive")
        manifest = _manifest()
        (staging / "manifest.json").write_text(
            json.dumps(manifest, indent=2) + "\n", encoding="utf-8"
        )
        staging.rename(output)
    return manifest


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--source", type=Path, default=Path("data/digiface1m"))
    p.add_argument("--pilot", type=Path, default=Path("data/face-pilot-v1"))
    p.add_argument("--previous", type=Path, default=Path("data/face-long-eval-v1"))
    p.add_argument("--output", type=Path, default=Path("data/face-confirm-v1"))
    args = p.parse_args()
    print(json.dumps(prepare(args.source, args.pilot, args.previous, args.output), indent=2))


if __name__ == "__main__":
    main()
