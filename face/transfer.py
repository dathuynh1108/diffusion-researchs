"""Inventory, copy or verify selected local face-study artifacts with Python 3.11+."""

import argparse
import hashlib
import json
import re
import stat
from pathlib import Path


def names(text):
    return "|".join(re.escape(name) for name in text.split())


# Each expression matches one entire path component. Never recurse over a run
# directory or use a path from an incoming manifest to open a payload file.
BENCHMARKS = names("""
    README.md means.csv per_seed.csv snapshot.py digiface-benchmarks.zip
    digiface-benchmarks.zip.sha256
""")
STUDY = (
    names("""
    REPORT.md REVIEW.md TABLES.md comparison.html comparison.png evaluation.json
    expected.json methods.csv per_seed.csv paired.csv trajectory.csv warnings.csv
    score.py paired_test.py tables.py view.py view.template.html gradients.py
    sampling.json sampling.py audit.py plot.py curves.csv short_trajectory.csv
    short_curves.csv balanced.csv interactions.csv rates_percent.csv prepare_eval.py
    phases.csv costs.csv gradient_summary.csv audit.json dynamics.py pace.py pace.png
""")
    + r"|gradients?-(?:warmup|A[0-7]|A5v2)-4[2-4]\.json"
)
RUN = r"run\.json|hashes\.json|(?:last|best)\.pt|ready\.json|epoch-[0-9]{4}\.json"
IMAGE = r"[0-9]+\.png"
PROFILES = {
    "benchmarks": [
        ("runs", "benchmarks", BENCHMARKS),
        ("runs", "face-full|face-long", STUDY),
    ],
    "checkpoints": [
        ("runs", "face-full", "results", "warmup|A[0-7]", "seed-4[2-4]", RUN),
        ("runs", "face-long", "results", "warmup|A0|A3|A5v2|A6|A7", "seed-4[2-4]", RUN),
    ],
    "data": [
        ("data", "face-pilot-v1|face-long-eval-v1", r"manifest\.json"),
        ("data", "face-pilot-v1", "train|val|test", "[0-9]+", IMAGE),
        ("data", "face-long-eval-v1", "val|test", "[0-9]+", IMAGE),
    ],
    "digiface": [("data", "digiface1m", "archives", r"subjects_[0-9]+-[0-9]+_[0-9]+_imgs\.zip")],
    "ms1mv2": [("data", "ms1mv2", r"faces_emore\.zip|manifest\.json")],
}


def check_type(path, directory=False):
    info = path.lstat()
    reparse = getattr(info, "st_file_attributes", 0) & stat.FILE_ATTRIBUTE_REPARSE_POINT
    expected = stat.S_ISDIR if directory else stat.S_ISREG
    if reparse or not expected(info.st_mode):
        raise ValueError(f"Unexpected file type, link or reparse point: {path}")


def checked_dir(path, *, create=False):
    """Inspect each existing ancestor before descending, including Windows junctions."""
    if ".." in path.parts or path.anchor.startswith(("\\\\", "//")):
        raise ValueError(f"Use a local directory without parent traversal: {path}")
    path = path.absolute()
    for directory in [*reversed(path.parents), path]:
        try:
            check_type(directory, directory=True)
        except FileNotFoundError:
            if not create:
                raise
            directory.mkdir()
    return path


def select(folder, pattern):
    for path in folder.iterdir():
        if re.fullmatch(pattern[0], path.name):
            check_type(path, directory=len(pattern) > 1)
            if len(pattern) == 1:
                yield path
            else:
                yield from select(path, pattern[1:])


def inventory(root, profiles):
    if (
        not isinstance(profiles, list)
        or not profiles
        or any(not isinstance(p, str) or p not in PROFILES for p in profiles)
        or len(set(profiles)) != len(profiles)
    ):
        raise ValueError("Expected unique, known transfer profiles")
    files = {}
    for profile in profiles:
        before = len(files)
        for pattern in PROFILES[profile]:
            for path in select(root, pattern):
                files[path.relative_to(root).as_posix()] = path
        if len(files) == before:
            raise ValueError(f"No eligible files for {profile} under {root}")
    return dict(sorted(files.items()))


def fingerprint(path, output=None):
    digest, size = hashlib.sha256(), 0
    with path.open("rb") as source:
        while block := source.read(1024 * 1024):
            digest.update(block)
            size += len(block)
            if output is not None:
                output.write(block)
    return {"bytes": size, "sha256": digest.hexdigest()}


def create(root, manifest, profiles):
    paths = inventory(checked_dir(root), profiles)
    checked_dir(manifest.parent)
    if manifest.is_symlink() or manifest.exists():
        raise FileExistsError(manifest)
    files = {key: fingerprint(path) for key, path in paths.items()}
    report = {
        "format": "face-transfer-v1",
        "profiles": sorted(profiles),
        "files": files,
    }
    with manifest.open("x", encoding="utf-8", newline="\n") as output:
        json.dump(report, output, indent=2, sort_keys=True)
        output.write("\n")
    return files


def unique_keys(pairs):
    result = dict(pairs)
    if len(result) != len(pairs):
        raise ValueError("Duplicate manifest field")
    return result


def verify(root, manifest, destination=None):
    checked_dir(manifest.parent)
    check_type(manifest)
    report = json.loads(manifest.read_text(encoding="utf-8"), object_pairs_hook=unique_keys)
    if not isinstance(report, dict) or report.get("format") != "face-transfer-v1":
        raise ValueError("Unknown manifest format")
    root = checked_dir(root)
    paths = inventory(root, report.get("profiles"))
    files = report.get("files")
    if not isinstance(files, dict) or not files:
        raise ValueError("Missing manifest files")
    if files.keys() != paths.keys():
        example = min(files.keys() ^ paths.keys())
        raise ValueError(f"Missing, unexpected or invalid path: {example!r}")
    for key, record in files.items():
        if (
            not isinstance(record, dict)
            or type(record.get("bytes")) is not int
            or record["bytes"] < 0
            or not isinstance(record.get("sha256"), str)
            or not re.fullmatch("[a-f0-9]{64}", record["sha256"])
        ):
            raise ValueError(f"Invalid fingerprint: {key}")
    if destination is not None:
        destination = destination.absolute()
        if root.is_relative_to(destination) or destination.is_relative_to(root):
            raise ValueError("Choose separate source and destination directories")
        checked_dir(destination, create=True)
        for parent in sorted({path.relative_to(root).parent for path in paths.values()}):
            checked_dir(destination / parent, create=True)
        for key in paths:
            if (destination / key).exists() or (destination / key).is_symlink():
                raise FileExistsError(destination / key)
    for key, path in paths.items():
        if destination is None:
            if fingerprint(path) != files[key]:
                raise ValueError(f"Size or SHA-256 mismatch: {key}")
            continue
        target = destination / key
        output = target.open("xb")
        try:
            with output:
                if fingerprint(path, output) != files[key]:
                    raise ValueError(f"Size or SHA-256 mismatch: {key}")
        except BaseException:
            target.unlink(missing_ok=True)
            raise
    return files


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="action", required=True)
    for action in ("create", "copy", "verify"):
        sub = commands.add_parser(action)
        sub.add_argument("manifest", type=Path)
        sub.add_argument("--root", type=Path, default=Path("."), help="Source or verification root")
        if action == "create":
            sub.add_argument("--profile", action="append", required=True, choices=sorted(PROFILES))
        if action == "copy":
            sub.add_argument("destination", type=Path)
    args = parser.parse_args(argv)
    try:
        if args.action == "create":
            files = create(args.root, args.manifest, args.profile)
        else:
            files = verify(args.root, args.manifest, getattr(args, "destination", None))
    except (OSError, ValueError) as error:
        parser.exit(1, f"Transfer failed: {error}\n")
    print(f"{args.action}: {len(files)} files, {sum(f['bytes'] for f in files.values()):,} bytes")


if __name__ == "__main__":
    main()
