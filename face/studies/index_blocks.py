"""Compare genuine pairs within and across filename blocks at equal index gaps."""

import argparse
import csv
from pathlib import Path

import numpy as np

from ..artifacts import inference_model
from ..data import _Folder
from ..evaluate import extract
from .paired_test import _split
from .score import SEEDS, TRAINING, checked_snapshot, panel
from .verification_errors import errors


def group_rates(numbers, labels, genuine, accepted):
    """Match both the identity and exact absolute filename difference."""
    i, j = genuine
    within = numbers[i] // 18 == numbers[j] // 18
    gaps = abs(numbers[i] - numbers[j])
    if not (labels[i] == labels[j]).all() or (gaps == 0).any():
        raise ValueError("Expected distinct images of the same identity")
    if numbers.min() < 0 or numbers.max() >= 72:
        raise ValueError("Unexpected source numbering")
    group = labels[i] * 72 + gaps
    available = np.intersect1d(group[within], group[~within])
    if not len(available):
        raise ValueError("No common within- and cross-block gaps")
    out = {"matched_identities": len(np.unique(available // 72)), "matched_groups": len(available)}
    for name, mask in [("within", within), ("across", ~within)]:
        counts = np.bincount(group[mask])[available]
        hits = np.bincount(group[mask], weights=accepted[mask])[available]
        out[name + "_pairs"] = int(mask.sum())
        out[name + "_tar"] = accepted[mask].mean()
        out[name + "_matched_pairs"] = int(counts.sum())
        out[name + "_matched_tar"] = (hits / counts).mean()
    return out


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--data", type=Path, default=Path("data/face-pilot-v1"))
    p.add_argument("--root", type=Path, default=Path("runs/face-long/results"))
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--device", default="cuda", choices=("cpu", "cuda"))
    args = p.parse_args()
    ds = _Folder(args.data / "val", 1400, False, False, set(), set(), cache_rgb=True)
    if ds.fingerprint != TRAINING["val"]:
        raise ValueError("Unexpected development set")
    numbers = np.array([int(path.stem) for path in ds.paths])
    split = _split(ds.labels)
    rows = []
    for m, s, e, path, run in panel(args.root, ("A0", "A3", "A5v2", "A6", "A7"), SEEDS, 77):
        net = inference_model(checked_snapshot(path, run, e)).to(args.device)
        z, y = extract(net, ds, args.device, 128)
        del net
        if y.tolist() != ds.labels:
            raise ValueError("Unexpected image order")
        accepted = ~errors(z, split).misses
        row = group_rates(numbers, split["index"], split["genuine"], accepted)
        rows.append({"method": m, "seed": s, **row})
    args.output.parent.mkdir(exist_ok=True, parents=True)
    with args.output.open("x", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


if __name__ == "__main__":
    main()
