"""Replay the four late-on arms against the factorial point estimates."""

import argparse
import csv
import math
from pathlib import Path

from . import image_counts

ARMS = ("A0", "A3", "A5v2", "U")


def run(on: Path, metrics: Path, out: Path, *, five=False):
    if out.exists():
        raise FileExistsError("Audit output already exists")
    with metrics.open(newline="", encoding="utf-8") as stream:
        records = [row for row in csv.DictReader(stream) if row["source"] == "on"]
    reference = {(row["method"], row["seed"]): row for row in records}
    expected = {(a, str(s)) for a in ARMS for s in (*image_counts.SEEDS, "mean")}
    if len(records) != len(reference) or set(reference) != expected:
        raise ValueError("Expected one late-on row per arm and seed plus the arm means")

    output = []
    for arm in ARMS:
        seeds = []
        for seed in image_counts.SEEDS:
            rows = image_counts._score(on / f"seed-{seed}" / f"{arm}.npz", five=five)
            points = image_counts._points(rows)
            image_counts._compare(reference[arm, str(seed)], points)
            seeds.append(points)
            output.extend(
                {"method": arm, "seed": seed, "source": "on", **row} for row in rows
            )
        mean = {k: math.fsum(r[k] for r in seeds) / len(seeds) for k in seeds[0]}
        image_counts._compare(reference[arm, "mean"], mean)

    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("x", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(output[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(output)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("on", "metrics", "out"):
        parser.add_argument("--" + name, type=Path, required=True)
    parser.add_argument("--five", action="store_true")
    run(**vars(parser.parse_args()))


if __name__ == "__main__":
    main()
