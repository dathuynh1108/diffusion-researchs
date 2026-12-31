"""Single-seed residual study on pilot validation only.

Each paired draw recalibrates its own development threshold on the same
resampled identities used to score it. Intervals describe identity variation
conditional on the fitted models. They do not include training randomness.
"""

import argparse
import csv
import hashlib
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from ..artifacts import inference_model
from ..data import _Folder
from ..evaluate import extract
from ..residual_study import config, variants
from .appearance import measure, teacher_views
from .eer_attribution import eer_draws
from .paired_test import _calibrate, _sample, _scores, _split
from .score import TRAINING, checked_snapshot, read, require
from .verification_errors import errors

FAR = 0.001
PAIRS = (("Residual", "A0"), ("Cosine", "A0"), ("Residual", "Cosine"))


def checkpoints(root, data, seed):
    folder = f"seed-{seed}"
    prefix = root / "warmup" / folder
    warmup = read(prefix / "run.json")
    base = config(data)
    # Local data paths may differ after moving a study between machines.
    base["data"]["root"] = warmup["config"]["data"]["root"]
    plans = variants(base, seed)
    require(warmup["config"] == plans["A0"], "Unexpected ArcFace warmup configuration")
    require(warmup["fingerprints"] == TRAINING, "Unexpected pilot fingerprints")
    with (prefix / "last.pt").open("rb") as f:
        digest = hashlib.file_digest(f, "sha256").hexdigest()
    marker = {"epochs": base["graph"]["start_epoch"], "sha256": digest}
    require(read(prefix / "ready.json") == marker, "Invalid warmup digest")
    rows = []
    for name in ("A0", "Residual", "Cosine"):
        directory = root / name / folder
        run = read(directory / "run.json")
        require(run["config"] == plans[name], f"Unexpected {name} configuration")
        require(run["shared_arcface_prefix"] == marker, f"Different {name} prefix")
        for key in ("world_size", "amp_enabled", "fingerprints"):
            require(run[key] == warmup[key], f"Inconsistent {name} {key}")
        rows.append((name, directory / "last.pt", run))
    return rows


def samples_for(split, draws=1000):
    rng = np.random.default_rng(101)
    samples = [_sample(split["sizes"], None)]
    while len(samples) <= draws:
        sample = _sample(split["sizes"], rng)
        if sample[1] and sample[2]:
            samples.append(sample)
    return samples


def weight_audit(z, blocks):
    """Compare both rules on the same frozen features, pooling all 8-view subsets.

    The cosine distance is symmetric, so combine both directions of each edge.
    Pool its weight across the panel before normalizing each rule separately.
    """
    x = F.normalize(z.double(), dim=-1)
    match = blocks[:, :, None] == blocks[:, None, :]
    within, uniform, one, _, direct = teacher_views(x @ x.transpose(1, 2), match)

    def distribution(target):
        delta = target - one
        w = torch.where(delta > 1e-7, delta, 0)
        w = w + w.transpose(-1, -2)
        return w / w.sum() if w.sum() > 0 else None

    def across(w):
        return float(w[~within].sum()) if w is not None else None

    multi, simple = distribution(direct), distribution(uniform)
    tv = None
    if multi is not None and simple is not None:
        tv = float((multi - simple).abs().sum() / 2)
    return {
        "residual_across_share": across(multi),
        "cosine_across_share": across(simple),
        "pair_weight_tv": tv,
    }


def score_model(z, blocks, split, samples, device):
    """Draw zero contains the observed panel. Every other row uses identity counts."""
    n = len(blocks)
    require(np.array_equal(split["index"], np.repeat(np.arange(n), 10)), "Unexpected image order")
    appearance = measure(z.reshape(n, 10, -1), blocks)
    weights = np.stack([s[0] for s in samples])
    curves = {
        label: weights @ appearance[k] / n
        for label, k in (
            ("within_cosine", "within_cosine"),
            ("across_cosine", "across_cosine"),
            ("cosine_gap", "gap"),
            ("adjusted_eta2", "adjusted"),
            ("same_nearest", "same_nearest"),
        )
    }
    curves["eer"] = eer_draws(z, split, samples, device)

    # _calibrate accepts a pair of draws per row. Use the same draw for both
    # because this is the development ROC on a single split.
    paired = [(s, s) for s in samples]
    cut = _calibrate(z, split, paired, np.array([FAR]))
    genuine = _scores(z, split)[1]
    i, j = split["genuine"]
    group = blocks.numpy().ravel()
    within = group[i] == group[j]
    hit = genuine < cut  # Negative cosine. Reject every boundary tie.
    for key, mask in (("within_tar", within), ("across_tar", ~within)):
        # Each identity contributes 8 within-block and 37 cross-block pairs.
        rates = hit[:, mask].reshape(len(samples), n, -1).mean(2)
        curves[key] = (rates * weights).sum(1) / n
    curves["tar"] = (8 * curves["within_tar"] + 37 * curves["across_tar"]) / 45
    curves["tar_gap"] = curves["within_tar"] - curves["across_tar"]

    outcome = errors(z, split, FAR)
    require(np.array_equal(~outcome.misses, hit[0]), "Threshold disagrees with error audit")
    counts = {
        "threshold": outcome.threshold,
        "genuine": len(genuine),
        "true_accepts": hit[0].sum(),
        "misses": outcome.misses.sum(),
        "within_genuine": within.sum(),
        "within_misses": outcome.misses[within].sum(),
        "across_genuine": (~within).sum(),
        "across_misses": outcome.misses[~within].sum(),
        "impostors": samples[0][2],
        "false_accepts": len(outcome.false_accepts),
        "far": len(outcome.false_accepts) / samples[0][2],
        **weight_audit(z.reshape(n, 10, -1), blocks),
    }
    return counts, curves


def summaries(results, seed, epochs):
    metrics, comparisons = [], []
    metadata = {"seed": seed, "epoch": epochs, "target_far": FAR}
    for name, (counts, curves) in results.items():
        observed = {k: v[0] for k, v in curves.items()}
        metrics.append({"method": name, **metadata, **counts, **observed})
    for m, ref in PAIRS:
        for key, series in results[m][1].items():
            delta = series - results[ref][1][key]
            low, high = np.quantile(delta[1:], [0.025, 0.975])
            comparisons.append(
                {
                    "method": m,
                    "control": ref,
                    **metadata,
                    "metric": key,
                    "draws": len(delta) - 1,
                    "delta": delta[0],
                    "ci95_low": low,
                    "ci95_high": high,
                }
            )
    return metrics, comparisons


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path("runs/face-residual-v1"))
    parser.add_argument("--data", type=Path, default=Path("data/face-pilot-v1"))
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--device", choices=("cuda", "cpu"), default="cuda")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.output.exists():
        raise FileExistsError(args.output)
    torch.set_num_threads(2)
    rows = checkpoints(args.root, args.data, args.seed)
    ds = _Folder(args.data / "val", 1400, False, False, set(), set(), cache_rgb=True)
    require(ds.fingerprint == TRAINING["val"], "Unexpected validation fingerprint")
    blocks = torch.tensor([int(p.stem) // 18 for p in ds.paths]).reshape(300, 10)
    split = _split(ds.labels)
    samples = samples_for(split)
    results = {}
    epochs = rows[0][2]["config"]["train"]["epochs"]
    for method, path, run in rows:
        net = inference_model(checked_snapshot(path, run, epochs)).to(args.device)
        z, y = extract(net, ds, args.device, run["config"]["eval"]["batch_size"])
        del net
        require(y.tolist() == ds.labels, "Validation image order changed")
        results[method] = score_model(z, blocks, split, samples, args.device)
        print(f"Scored {method} at epoch {epochs}", flush=True)
    metrics, contrasts = summaries(results, args.seed, epochs)
    args.output.mkdir(parents=True, exist_ok=False)
    for name, table in (("metrics", metrics), ("contrasts", contrasts)):
        with (args.output / f"{name}.csv").open("x", encoding="utf-8", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=list(table[0]), lineterminator="\n")
            writer.writeheader()
            writer.writerows(table)


if __name__ == "__main__":
    main()
