"""Evaluate the fixed 77- and 30-epoch DigiFace panels on fresh identities."""

import argparse
import hashlib
import json
import math
from collections import Counter
from pathlib import Path

import torch

from ..artifacts import inference_model, load_snapshot, write_json
from ..data import _Folder
from ..evaluate import _summary, check_split, extract
from ..experiments import read_config, resolve
from ..metrics import verify
from ..probe import probe
from .paired_test import FARS, METHODS, contrasts, paired_test
from .prepare_eval import FRESH_FINGERPRINTS, OFFSETS, PILOT_FINGERPRINTS, SEED, SHA256

TRAINING = {name: PILOT_FINGERPRINTS[name] for name in ("train", "val")}
CONFIG = Path(__file__).resolve().parents[1] / "configs" / "pilot.json"
SEEDS = (42, 43, 44)
LONG_EPOCHS = 77
SHORT_EPOCHS = 30
MAX_PAIRS = 13_000_000


def require(condition, message):
    if not condition:
        raise ValueError(message)


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def checked_snapshot(path, run, epoch):
    state = load_snapshot(path)
    for field in ("config", "world_size", "amp_enabled", "fingerprints"):
        require(state[field] == run[field], f"{field} mismatch in {path}")
    require(state["epoch"] == epoch and state["encoder"], f"Wrong endpoint in {path}")
    return state


def check_config(run, base, method, seed, path):
    expected = resolve(base, "A5" if method == "A5v2" else method, seed)
    expected["experiment"] = method
    cfg = run["config"]
    # The original panel predates the conditional term multiplier.
    expected["graph"].pop("conditional_multiplier", None)
    actual_graph = cfg["graph"].copy()
    factor = actual_graph.pop("conditional_multiplier", 1.0)
    require(factor == (10.0 if method == "A5v2" else 1.0), f"Wrong multiplier: {path}")
    require(dict(cfg, graph=actual_graph) == expected, f"Config mismatch: {path}")
    require(run["fingerprints"] == TRAINING, f"Training fingerprint mismatch: {path}")
    require(run["samples"] == {"train": 44800, "val": 3000}, f"Training counts: {path}")
    require(run["world_size"] == 1 and run["amp_enabled"] is True, f"Runtime: {path}")
    require(
        run["graph_scope"] == "per-rank" and run["eligible_ids"] == 1400,
        f"Sampler: {path}",
    )


def results_dir(root):
    """Accept a training output directory or the original study wrapper around results/."""
    if (root / "warmup").is_dir():
        require(not (root / "results" / "warmup").is_dir(), f"Ambiguous results: {root}")
        return root
    return root / "results"


def panel(root, methods, seeds, epochs, *, short=False):
    """Validate the whole arm and its shared two-epoch warmup before touching test."""
    results = results_dir(root)
    base = read_config(
        CONFIG,
        [
            "data.cache_rgb=true",
            "train.workers=0",
            "train.batches_per_epoch=150",
            f"train.epochs={epochs}",
        ],
    )
    rows, hashes = [], set()
    for seed in seeds:
        prefix = results / "warmup" / f"seed-{seed}"
        warmup = read(prefix / "run.json")
        if not hashes:
            base["data"]["root"] = warmup["config"]["data"]["root"]
        check_config(warmup, base, "A0", seed, prefix)
        with (prefix / "last.pt").open("rb") as source:
            digest = hashlib.file_digest(source, "sha256").hexdigest()
        marker = read(prefix / "ready.json")
        require(
            marker == {"epochs": 2, "sha256": digest} and digest not in hashes,
            f"Invalid warmup: {prefix}",
        )
        hashes.add(digest)
        for method in methods:
            directory = results / method / f"seed-{seed}"
            run = read(directory / "run.json")
            check_config(run, base, method, seed, directory)
            require(run["shared_arcface_prefix"] == marker, f"Different prefix: {directory}")
            for epoch in range(1, epochs + 1):
                path = directory / f"epoch-{epoch:04d}.json"
                if epoch <= marker["epochs"]:
                    require(
                        path.read_bytes() == (prefix / path.name).read_bytes(),
                        f"Different warmup log: {path}",
                    )
                record = read(path)
                require(
                    record["epoch"] == epoch and math.isfinite(record["train"]["loss"]),
                    f"Invalid epoch: {path}",
                )
                require("test" not in record.get("validation", {}), f"Early test: {path}")
            path = directory / "last.pt"
            checked_snapshot(path, run, epochs)
            label = "S" + method[1:] if short else method
            rows.append((label, seed, epochs, path, run))
            print(f"Verified {label} seed={seed} epoch={epochs}")
    return rows


def fresh_splits(data):
    manifest = read(data / "manifest.json")
    require(
        manifest["seed"] == SEED
        and manifest["sha256"] == SHA256
        and manifest["identity_overlap"] == 0
        and manifest["decoded_rgb_overlap"] == 0,
        "Invalid fresh cohort manifest",
    )
    require(
        manifest["pilot_identities_checked"] == 2000 and manifest["pilot_images_checked"] == 50800,
        "Pilot overlap audit is incomplete",
    )
    require(
        {k: v["fingerprint"] for k, v in manifest["splits"].items()} == FRESH_FINGERPRINTS,
        "Unexpected fresh cohort fingerprints",
    )
    datasets, ids, images = {}, set(), set()
    for name, offset in OFFSETS.items():
        info = manifest["splits"][name]
        ds = _Folder(data / name, offset, False, False, ids, images, cache_rgb=True)
        require(
            ds.fingerprint == info["fingerprint"],
            f"Decoded {name} fingerprint mismatch",
        )
        counts = Counter(ds.labels)
        require(len(counts) == 500 and set(counts.values()) == {10}, f"Invalid {name} sizes")
        require(
            all(2000 <= int(identity) < 4000 for identity in ids),
            "Unexpected source ID",
        )
        check_split(ds, MAX_PAIRS)
        datasets[name] = ds
    return datasets


def cross_check(reports, paired, seeds):
    """Reconcile every observed paired estimate with independent exhaustive scoring."""
    rates = {
        (r["experiment"], r["seed"], p["target_far"]): p["test"]
        for r in reports
        for p in r["operating_points"]
    }
    for method, control in contrasts({r["experiment"] for r in reports}):
        name = f"{method}_vs_{control}"
        for point, target in zip(paired["comparisons"][name], FARS, strict=True):
            require(
                point["supported"] and point["target_far"] == target,
                f"Missing FAR: {name}",
            )
            for rate in ("tar", "far"):
                key, deltas = "delta_" + rate, []
                for seed in seeds:
                    diff = rates[method, seed, target][rate] - rates[control, seed, target][rate]
                    require(
                        abs(point["per_seed"][str(seed)][key] - diff) < 1e-12,
                        f"Different {name} seed={seed} {rate}@{target}",
                    )
                    deltas.append(diff)
                require(
                    abs(point[key] - sum(deltas) / len(seeds)) < 1e-12,
                    f"Mean mismatch: {name}",
                )

    for method, points in paired["schedule_interactions"].items():
        short = "S" + method[1:]
        for point in points:
            target = point["target_far"]
            for rate in ("tar", "far"):
                key = "delta_" + rate
                deltas = []
                for seed in seeds:
                    change = rates[method, seed, target][rate] - rates[short, seed, target][rate]
                    baseline = rates["A0", seed, target][rate] - rates["S0", seed, target][rate]
                    deltas.append(change - baseline)
                    require(
                        abs(deltas[-1] - point["per_seed"][str(seed)][key]) < 1e-12,
                        f"Schedule interaction mismatch for {method} seed {seed}",
                    )
                require(
                    abs(sum(deltas) / len(seeds) - point[key]) < 1e-12,
                    f"Mean schedule interaction mismatch for {method}",
                )


def score(args):
    output = args.output or args.root / "evaluation.json"
    if output.exists():
        raise FileExistsError(output)
    rows = panel(args.root, METHODS, SEEDS, LONG_EPOCHS)
    short = [name for name in METHODS if name != "A5v2"]
    old = args.short_root or args.root.parent / "face-full"
    rows.extend(panel(old, short, SEEDS, SHORT_EPOCHS, short=True))

    datasets = fresh_splits(args.data)
    fingerprints = {name: ds.fingerprint for name, ds in datasets.items()}
    labels = {name: torch.tensor(ds.labels) for name, ds in datasets.items()}
    reports, embeddings = [], {}
    for name, seed, epoch, path, run in rows:
        cfg = run["config"]
        model = inference_model(checked_snapshot(path, run, epoch)).to(args.device)
        vectors = {}
        for split, ds in datasets.items():
            vectors[split], y = extract(model, ds, args.device, cfg["eval"]["batch_size"])
            require(torch.equal(y, labels[split]), f"Different {split} order: {path}")
        del model
        embeddings[name, seed] = vectors
        metrics = verify(
            (vectors["val"], labels["val"]),
            (vectors["test"], labels["test"]),
            fars=FARS,
            max_pairs=MAX_PAIRS,
            bootstrap=0,
            balanced=True,
        )
        diagnostic = probe(vectors["val"], labels["val"], p=cfg["train"]["p"], k=cfg["train"]["k"])
        reports.append(
            {
                "experiment": name,
                "seed": seed,
                "epoch": epoch,
                "graph": cfg["graph"],
                "val_probe": diagnostic,
                **metrics,
            }
        )
        print(f"Scored {name} seed={seed} ({len(reports)}/{len(rows)})")
    del ds, datasets
    print("Computing paired identity bootstrap")
    ranking = {}
    paired = paired_test(embeddings, labels, draws=1000, seed=101, ranking=ranking)
    cross_check(reports, paired, SEEDS)
    for report in reports:
        report["test_ranking"] = ranking[report["experiment"], report["seed"]]
    output.parent.mkdir(parents=True, exist_ok=True)
    write_json(
        output,
        {
            "split": "test",
            "methods": list(METHODS),
            "seeds": list(SEEDS),
            "epochs": LONG_EPOCHS,
            "short_epochs": SHORT_EPOCHS,
            "fingerprints": fingerprints,
            "training_fingerprints": TRAINING,
            "selection": "Fixed final epochs, thresholds calibrated on fresh validation identities.",
            "test_ranking_note": "Descriptive test ROC only. Never used for calibration or selection.",
            "summary": _summary(reports, "test"),
            "val_summary": _summary(reports, "val"),
            "runs": reports,
            "paired": paired,
        },
    )
    print(f"Cross-checks passed. Wrote {output}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--root", type=Path, required=True, help="77-epoch study directory, e.g. runs/face-long"
    )
    parser.add_argument(
        "--short-root",
        type=Path,
        help="30-epoch study directory, defaults to a sibling named face-full",
    )
    parser.add_argument(
        "--data",
        type=Path,
        required=True,
        help="Fresh cohort directory from face.studies.prepare_eval",
    )
    parser.add_argument(
        "--device",
        type=torch.device,
        default=torch.device("cuda"),
        help="Encoder inference device (default: cuda)",
    )
    parser.add_argument(
        "--output", type=Path, help="New report file (default: ROOT/evaluation.json)"
    )
    score(parser.parse_args())


if __name__ == "__main__":
    main()
