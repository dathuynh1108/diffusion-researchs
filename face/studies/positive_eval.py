"""Score the five fixed epoch-77 arms on one DigiFace panel at FAR 0.001.

All methods share the same paired identity draws. Each model recalibrates on
the validation draw before scoring the independent test draw. Intervals are
conditional on one training seed. Only aggregate results leave memory.
"""

import argparse
import csv
import hashlib
import math
from pathlib import Path

import numpy as np
import torch

from ..artifacts import inference_model, write_json
from ..evaluate import extract
from ..positive_study import check_prefix, plans
from .paired_test import _paired_draws, _split
from .residual_benchmark import held_out_rates
from .score import TRAINING, checked_snapshot, fresh_splits, read, require

ARMS = ("A0", "Cosine", "Residual", "Degree", "Pooled")
PAIRS = (
    ("Residual", "Degree"),
    ("Pooled", "Cosine"),
    ("Residual", "Cosine"),
    ("Cosine", "A0"),
    ("Residual", "A0"),
    ("Degree", "A0"),
    ("Pooled", "A0"),
)
EPOCHS = 77
FAR = 0.001
DRAWS = 1000
DRAW_SEED = 101
PANEL_SIZES = {"prior": 500, "confirm": 1000}
RUNTIME = ("device", "python", "numpy", "torch", "cuda", "world_size", "amp_enabled")


def _digest(path):
    with path.open("rb") as src:
        return hashlib.file_digest(src, "sha256").hexdigest()


def checkpoints(root, seed):
    """Check the entire matched study before opening either evaluation cohort."""
    folder = f"seed-{seed}"
    prefix = root / "warmup" / folder
    warmup = read(prefix / "run.json")
    design = plans(Path("data/face-pilot-v1"), seed)
    # The saved path may be on another machine. All runs must still agree on it.
    for method in ARMS:
        design[method]["data"]["root"] = warmup["config"]["data"]["root"]
        require(design[method]["train"]["epochs"] == EPOCHS, "Unexpected schedule")
    marker = check_prefix(prefix, design["A0"])
    require(marker["epochs"] == 2, "Unexpected ArcFace prefix length")
    require(warmup["samples"] == {"train": 44800, "val": 3000}, "Unexpected pilot counts")
    require(
        warmup["eligible_ids"] == 1400
        and warmup["excluded_ids"] == warmup["excluded_images"] == 0
        and warmup["graph_scope"] == "per-rank"
        and warmup["rank_ids_disjoint"] is True,
        "Unexpected sampler",
    )
    runtime = {key: warmup[key] for key in RUNTIME}
    require(
        runtime["world_size"] == 1
        and runtime["amp_enabled"] is (runtime["device"] != "cpu")
        and all(runtime[k] for k in ("device", "python", "numpy", "torch"))
        and (not runtime["amp_enabled"] or runtime["cuda"]),
        "Invalid training runtime",
    )
    checked_snapshot(prefix / "last.pt", warmup, marker["epochs"])
    rows, digests = [], {}
    for method in ARMS:
        directory = root / method / folder
        run = read(directory / "run.json")
        # branch() copies the prefix manifest and changes only these two fields.
        expected = dict(warmup, config=design[method], shared_arcface_prefix=marker)
        require(run == expected, f"Different {method} run, configuration or prefix")
        for epoch in range(1, EPOCHS + 1):
            path = directory / f"epoch-{epoch:04d}.json"
            if epoch <= marker["epochs"]:
                require(path.read_bytes() == (prefix / path.name).read_bytes(), f"Fork: {path}")
            record = read(path)
            require(
                record["epoch"] == epoch
                and math.isfinite(record["train"]["loss"])
                and "test" not in record["validation"]
                and 0 <= record["validation"]["val"]["eer"] <= 1,
                f"Invalid epoch record: {path}",
            )
        path = directory / "last.pt"
        state = checked_snapshot(path, run, EPOCHS)
        require(
            state["scheduler"]["T_max"] == state["scheduler"]["last_epoch"] == EPOCHS
            and state["best_eer"] == record["best_eer"],
            f"Endpoint disagrees with schedule or log: {path}",
        )
        del state
        digests[method] = _digest(path)
        rows.append((method, path, run))
    return rows, {
        "training_runtime": runtime,
        "training_fingerprints": TRAINING,
        "shared_arcface_prefix": marker,
        "checkpoint_sha256": digests,
    }


def load_panel(panel):
    """The selected loader verifies the manifest, fingerprints and disjoint IDs."""
    if panel == "prior":
        data = fresh_splits(Path("data/face-long-eval-v1"))
    elif panel == "confirm":
        from .prepare_confirm import confirm_splits

        data = confirm_splits(Path("data/face-confirm-v1"))
    else:
        raise ValueError("Expected prior or confirm")
    require(set(data) == {"val", "test"}, "Expected only calibration and test splits")
    n = PANEL_SIZES[panel]
    for ds in data.values():
        ids = np.unique(ds.labels)
        require(
            len(ids) == n and np.array_equal(ds.labels, np.repeat(ids, 10)),
            "Expected ten consecutive views per identity in sorted order",
        )
    require(set(data["val"].labels).isdisjoint(data["test"].labels), "Overlapping IDs")
    return data


def summaries(results, context):
    """Draw zero is observed. Center the seven TAR contrasts before taking maxima."""
    metrics, contrasts = [], []
    for method in ARMS:
        counts, curves = results[method]
        row = {"method": method, **context, **counts}
        for key, values in curves.items():
            require(
                values.shape == (DRAWS + 1,) and np.isfinite(values).all(),
                f"Invalid {method} {key} draws",
            )
            row[key] = values[0]
            row[key + "_ci95_low"], row[key + "_ci95_high"] = np.quantile(
                values[1:], [0.025, 0.975]
            )
        metrics.append(row)
    tar = np.stack([results[m][1]["tar"] - results[c][1]["tar"] for m, c in PAIRS])
    maxima = np.abs(tar[:, 1:] - tar[:, :1]).max(axis=0)
    radius = float(np.quantile(maxima, 0.95, method="higher"))
    for method, control in PAIRS:
        for key, values in results[method][1].items():
            delta = values - results[control][1][key]
            low, high = np.quantile(delta[1:], [0.025, 0.975])
            contrasts.append(
                {
                    "method": method,
                    "control": control,
                    **context,
                    "metric": key,
                    "delta": delta[0],
                    "ci95_low": low,
                    "ci95_high": high,
                    "simultaneous95_low": delta[0] - radius if key == "tar" else None,
                    "simultaneous95_high": delta[0] + radius if key == "tar" else None,
                }
            )
    return metrics, contrasts, radius


def score(root, seed, panel, device, output):
    if output.exists():
        raise FileExistsError(output)
    rows, provenance = checkpoints(root, seed)
    data = load_panel(panel)
    val, test = (_split(data[name].labels) for name in ("val", "test"))
    blocks = np.array([int(p.stem) // 18 for p in data["test"].paths])
    samples = _paired_draws(val, test, DRAWS, DRAW_SEED)
    require(len(samples) == DRAWS + 1, "Incomplete paired draws")
    results = {}
    for method, path, run in rows:
        require(_digest(path) == provenance["checkpoint_sha256"][method], f"Changed {path}")
        net = inference_model(checked_snapshot(path, run, EPOCHS)).to(device)
        z = {}
        for split, ds in data.items():
            z[split], labels = extract(net, ds, device, run["config"]["eval"]["batch_size"])
            require(labels.tolist() == ds.labels, f"Unexpected {split} order for {method}")
        del net
        results[method] = held_out_rates(z, val, test, blocks, samples, device, target=FAR)
        print(f"Scored {method} seed={seed} epoch={EPOCHS} panel={panel}", flush=True)
    context = {"panel": panel, "seed": seed, "epoch": EPOCHS, "target_far": FAR, "draws": DRAWS}
    metrics, contrasts, radius = summaries(results, context)
    output.mkdir(parents=True, exist_ok=False)
    for name, table in (("metrics", metrics), ("contrasts", contrasts)):
        with (output / f"{name}.csv").open("x", encoding="utf-8", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=list(table[0]), lineterminator="\n")
            writer.writeheader()
            writer.writerows(table)
    write_json(
        output / "metadata.json",
        {
            **context,
            **provenance,
            "evaluation_device": str(device),
            "fingerprints": {k: ds.fingerprint for k, ds in data.items()},
            "identities_per_split": PANEL_SIZES[panel],
            "views_per_identity": 10,
            "arms": ARMS,
            "contrasts_method_minus_control": PAIRS,
            "bootstrap_seed": DRAW_SEED,
            "intervals": (
                "Pointwise 95% percentile intervals conditional on one training seed. "
                "Identity draws are independent between splits and shared across arms. "
                "Calibrate per arm on each validation draw, then apply to its test draw."
            ),
            "simultaneous95": (
                "Seven TAR contrasts on this panel only. Half-width is the 95th percentile "
                "(higher) of each draw's maximum absolute deviation from observed deltas."
            ),
            "simultaneous95_half_width": radius,
            "metrics": (
                "Rates and deltas are fractions. FAR is achieved test FAR. "
                "Equal-budget TAR and EER describe the test ROC only. "
                "Within and across refer to filename blocks of 18 views."
            ),
        },
    )


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root", type=Path, default=Path("runs/face-positive77-v1"))
    p.add_argument("--seed", type=int, default=43)
    p.add_argument("--panel", choices=PANEL_SIZES, required=True)
    p.add_argument("--device", choices=("cpu", "cuda"), default="cuda")
    p.add_argument("--output", type=Path, required=True)
    args = p.parse_args()
    torch.set_num_threads(2)
    score(**vars(args))


if __name__ == "__main__":
    main()
