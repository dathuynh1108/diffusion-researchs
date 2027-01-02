"""Prepare or encode the third through sixth disjoint draws without scoring."""

import argparse
import copy
import hashlib
import json
import random
import zipfile
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import torch

from ..data import SIZE
from . import image_fit_data, image_train, metric_encode, metric_study
from . import image_five_panel as five
from . import image_reserve as reserve

_DRAWS = ("fresh", "confirm", "mirror", "margin")


def _ranges(draw="fresh"):
    n = five.PER_SPLIT
    start = (2 + _DRAWS.index(draw)) * 2 * n
    return {"val": [start, start + n], "test": [start + n, start + 2 * n]}


def _subjects(draw="fresh"):
    ranges = _ranges(draw)
    subjects = list(five.SUBJECTS)
    if len(subjects) < ranges["test"][1]:
        raise ValueError("Insufficient subjects for the fresh draw")
    random.Random(five.SEED).shuffle(subjects)
    return {name: sorted(subjects[lo:hi]) for name, (lo, hi) in ranges.items()}


def _manifest(draw="fresh"):
    manifest = {
        **reserve._manifest(),
        "subject_slices": _ranges(draw),
        "reserve_identities_checked": 2 * five.PER_SPLIT,
        "reserve_images_checked": 2 * five.PER_SPLIT * five.VIEWS,
    }
    for previous in _DRAWS[: _DRAWS.index(draw)]:
        manifest[f"{previous}_identities_checked"] = 2 * five.PER_SPLIT
        manifest[f"{previous}_images_checked"] = 2 * five.PER_SPLIT * five.VIEWS
    return manifest


def _inventory(pilot, primary, five_dir, reserve_dir, previous):
    ids, pixels = reserve._inventory(pilot, primary, five_dir)
    reserve._read_panel(
        reserve_dir,
        reserve._subjects(),
        reserve._manifest(),
        ids,
        pixels,
        cache=False,
    )
    for draw, folder in previous.items():
        reserve._read_panel(
            folder, _subjects(draw), _manifest(draw), ids, pixels, cache=False
        )
    return ids, pixels


def prepare(
    archive: Path,
    pilot: Path,
    primary: Path,
    five_dir: Path,
    reserve_dir: Path,
    out: Path,
    previous_fresh: Path | None = None,
    previous_confirm: Path | None = None,
    previous_mirror: Path | None = None,
) -> dict:
    """Verify the complete ZIP and all previous panels before publishing this draw."""
    if out.exists():
        raise FileExistsError(out)
    previous = {}
    if previous_fresh is not None:
        previous["fresh"] = previous_fresh
    if previous_confirm is not None:
        if previous_fresh is None:
            raise ValueError("--previous-confirm requires --previous-fresh")
        previous["confirm"] = previous_confirm
    if previous_mirror is not None:
        if previous_confirm is None:
            raise ValueError(
                "--previous-mirror requires --previous-fresh and --previous-confirm"
            )
        previous["mirror"] = previous_mirror
    draw = _DRAWS[len(previous)]
    if archive.name != five.ARCHIVE or archive.stat().st_size != five.ARCHIVE_SIZE:
        raise ValueError("Unexpected DigiFace archive name or size")
    with archive.open("rb") as stream:
        if hashlib.file_digest(stream, "sha256").hexdigest() != reserve.ARCHIVE_SHA256:
            raise ValueError("Archive SHA-256 mismatch")
        stream.seek(0)
        with zipfile.ZipFile(stream) as source:
            five._verify_archive(source)
            ids, pixels = _inventory(pilot, primary, five_dir, reserve_dir, previous)
            manifest = {**_manifest(draw), "splits": {}}
            out.parent.mkdir(parents=True, exist_ok=True)
            with TemporaryDirectory(dir=out.parent, prefix=out.name + "-") as temp:
                stage = Path(temp)
                for name, subjects in _subjects(draw).items():
                    five._extract(source, stage / name, subjects)
                    _, record = five._split(
                        stage, name, subjects, ids, pixels, cache=False
                    )
                    manifest["splits"][name] = record
                (stage / "manifest.json").write_text(
                    json.dumps(manifest, indent=2) + "\n", encoding="utf-8"
                )
                stage.rename(out)
    return manifest


def _inputs(source: Path) -> tuple[str, dict[str, np.ndarray]]:
    manifest = json.loads((source / "manifest.json").read_text(encoding="utf-8"))
    if not isinstance(manifest, dict):
        raise TypeError("Invalid five-view manifest")
    for draw in _DRAWS:
        if manifest.get("subject_slices") == _ranges(draw):
            break
    else:
        raise ValueError("Unexpected five-view manifest subject slices")
    panel = reserve._read_panel(
        source,
        _subjects(draw),
        _manifest(draw),
        set(),
        set(),
        cache=True,
    )
    shape = (five.PER_SPLIT, five.VIEWS, SIZE, SIZE, 3)
    return draw, {
        name: np.stack(data.cache).reshape(shape) for name, data in panel.items()
    }


@torch.inference_mode()
def encode(original: Path, source: Path, out: Path, device: torch.device) -> None:
    """Encode original views and, on draw five only, their horizontal reflections."""
    if out.exists():
        raise FileExistsError(out)
    draw, pixels = _inputs(source)
    variants = ("vectors", "flipped") if draw == "mirror" else ("vectors",)
    out.parent.mkdir(parents=True, exist_ok=True)
    rows = []
    with TemporaryDirectory(dir=out.parent, prefix=out.name + "-") as temp:
        stage = Path(temp)
        for seed in image_train.SEEDS:
            folder = original / "results" / f"seed-{seed}"
            cpu = image_fit_data._encoder(folder, seed, "A0").eval()
            model = copy.deepcopy(cpu).to(device)
            digests, errors = {}, {}
            for variant in variants:
                arrays = {}
                for name, images in pixels.items():
                    if variant == "flipped":
                        images = np.flip(images, axis=-2).copy()
                    z = metric_encode._encode(model, images, device)
                    for key, value in metric_encode._check(cpu, images, z).items():
                        errors[key] = max(errors.get(key, 0), value)
                    arrays[name] = z
                suffix = "-flip" if variant == "flipped" else ""
                path = stage / f"seed-{seed}{suffix}.npz"
                np.savez(path, **arrays)
                digests[variant] = image_train.sha(path)
            rows.append(
                {
                    "seed": seed,
                    "images": 2 * five.PER_SPLIT * five.VIEWS,
                    "checked": 16 * len(variants),
                    "checkpoint": image_train.sha(folder / "A0" / "final.pt"),
                    **digests,
                    **errors,
                }
            )
            print(seed, errors, flush=True)
        metric_study._save(stage / "audit.csv", rows)
        stage.rename(out)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    extract = commands.add_parser("prepare")
    for name in ("archive", "pilot", "primary", "five-dir", "reserve-dir", "out"):
        extract.add_argument("--" + name, type=Path, required=True)
    extract.add_argument(
        "--previous-fresh",
        type=Path,
        help="Verify the third draw before preparing a later draw.",
    )
    extract.add_argument(
        "--previous-confirm",
        type=Path,
        help="Verify the fourth draw too before preparing the fifth or sixth.",
    )
    extract.add_argument(
        "--previous-mirror",
        type=Path,
        help="Verify draws three through five and prepare the sixth (margin).",
    )
    embed = commands.add_parser("encode")
    for name in ("original", "source", "out"):
        embed.add_argument("--" + name, type=Path, required=True)
    embed.add_argument("--device", type=torch.device, default="mps")
    args = vars(parser.parse_args())
    torch.set_num_threads(2)
    if args.pop("command") == "prepare":
        print(json.dumps(prepare(**args), indent=2))
    else:
        encode(**args)


if __name__ == "__main__":
    main()
