"""Verify new ArcFace trajectories and bind the measured vectors to each model."""

import argparse
import csv
import json
from pathlib import Path

import torch

from .. import artifacts
from . import (
    image_curves,
    image_export,
    image_late,
    image_on,
    image_on_extract,
    image_train,
)


def _equal(first, second):
    if type(first) is not type(second):
        return False
    if isinstance(first, torch.Tensor):
        return first.dtype == second.dtype and torch.equal(first, second)
    if isinstance(first, dict):
        return first.keys() == second.keys() and all(
            _equal(first[k], second[k]) for k in first
        )
    if isinstance(first, (tuple, list)):
        return len(first) == len(second) and all(
            _equal(x, y) for x, y in zip(first, second, strict=True)
        )
    return first == second


def _portable(history):
    return [
        {k: v for k, v in epoch.items() if k not in image_late.TIMING}
        for epoch in history
    ]


def audit_seed(base, original, seed):
    """Compare actual tensors. Archive digests also depend on time measurements."""
    first = image_late._read(base / "prefix")
    old_first = image_late._read(original / "prefix")
    same_prefix = all(
        _equal(first[k], old_first[k])
        for k in ("encoder", "head", "optimizer", "scheduler")
    )
    fork = image_on._fork(base, seed)
    if (
        first["epoch"] != 2
        or fork["prefix"] != image_train.sha(base / "prefix/final.pt")
        or fork["history"][:2] != first["history"]
        or first["config"] != fork["config"]
        or any(first[k] != fork[k] for k in image_on.RUNTIME)
    ):
        raise ValueError("Broken reference to the ArcFace prefix")
    del first, old_first
    a, b = image_late._read(base / "A0"), image_late._read(original / "A0")
    expected = json.loads((original / "done.json").read_text())["A0"]
    if (
        image_train.sha(original / "A0/final.pt") != expected
        or b["prefix"] != image_train.sha(original / "prefix/final.pt")
        or a["config"]["seed"] != seed
        or b["config"]["seed"] != seed
        or a["fingerprints"] != b["fingerprints"]
    ):
        raise ValueError("Mismatched reference experiment")
    errors = json.loads((base / "replay.json").read_text())
    if set(errors) != a["history"][
        image_train.FORK_EPOCH
    ].keys() - image_late.TIMING or any(
        not 0 <= x < float("inf") for x in errors.values()
    ):
        raise ValueError("Invalid replay")
    return {
        "seed": seed,
        "matched_epoch2": same_prefix,
        "epoch31_fields": len(errors),
        "epoch31_max_abs_error": max(errors.values()),
        "matched_history": _equal(_portable(a["history"]), _portable(b["history"])),
        "matched_epoch77": _equal(a["encoder"], b["encoder"]),
    }


def _write(out, rows):
    with out.open("x", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def _training(base, seed):
    """Count shared ArcFace epochs once. Exclude the one-epoch replay."""
    for arm in image_on.ARMS:
        _, history = image_curves._history(base / arm / "history.json", seed, arm)
        for epoch, row in enumerate(history, start=1):
            shared = epoch <= image_train.FORK_EPOCH
            if not shared or arm == "A0":
                values = image_curves._epoch(row, seed, arm, epoch)
                yield {**values, "shared_prefix": int(shared)}


def run(root, original, panels, out, exports=None):
    if exports is not None and exports.exists():
        raise FileExistsError(exports)
    if out.exists():
        raise FileExistsError(out)
    if root.resolve() == original.resolve():
        raise ValueError("Different runs required")
    inputs = {
        key: image_export._inputs(panels / key_path, image_on_extract.PANELS[key])
        for key, key_path in (
            ("main", "face-return-eval"),
            ("five", "face-five"),
            ("reserve", "face-reserve"),
        )
    }
    histories, checks, training = [], [], []
    for seed in image_train.SEEDS:
        name = f"seed-{seed}"
        base = root / "on" / name
        models = image_on.verify(base, seed)
        histories.append(audit_seed(base, original / name, seed))
        hashes = {k: image_train.sha(base / k / "final.pt") for k in models}
        training.extend(_training(base, seed))
        scripts = {}
        if exports is not None and seed == 42:
            for arm in models:
                dest = exports / name / f"{arm}.pt"
                artifacts.export(base / arm / "final.pt", dest)
                scripts[arm] = torch.jit.load(str(dest), map_location="cpu")
        for protocol, images in inputs.items():
            directory = root / protocol / name
            panel = "face-return-eval" if protocol == "main" else f"face-{protocol}"
            expected = {
                "protocol": protocol,
                "panel_sha256": image_train.sha(panels / panel / "manifest.json"),
                "models": hashes,
                "embeddings": {
                    k: image_train.sha(directory / f"{k}.npz") for k in hashes
                },
            }
            if expected != json.loads((directory / "provenance.json").read_text()):
                raise ValueError("Export provenance mismatch")
            for arm, model in models.items():
                saved = image_export._saved(
                    directory / f"{arm}.npz", image_on_extract.PANELS[protocol]
                )
                measured = image_export._infer(model, images)
                errors = image_export._compare(measured, saved)
                script = {}
                if arm in scripts:
                    restored = image_export._infer(scripts[arm], images)
                    script = image_export._compare(restored, measured, scripted=True)
                checks.append(
                    dict(
                        seed=seed,
                        arm=arm,
                        protocol=protocol,
                        images=len(images),
                        pairs=12,
                        **errors,
                        **{f"script_{key}": script.get(key) for key in errors},
                    )
                )
        del models
        print("Verified", histories[-1], flush=True)
    out.mkdir(parents=True, exist_ok=False)
    _write(out / "training.csv", training)
    _write(out / "history_audit.csv", histories)
    _write(out / "encoder_audit.csv", checks)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("root", "original", "panels", "out"):
        parser.add_argument("--" + key, type=Path, required=True)
    parser.add_argument("--exports", type=Path, help="Export and replay seed 42")
    torch.set_num_threads(3)
    run(**vars(parser.parse_args()))
