"""Score three frozen residual-study arms on the prior 500+500 DigiFace cohorts."""

import argparse
import csv
from pathlib import Path

import numpy as np
import torch

from ..artifacts import inference_model
from ..evaluate import extract
from .eer_attribution import eer_draws
from .paired_test import _calibrate, _paired_draws, _scores, _split, _test_rates
from .residual_eval import FAR, checkpoints, summaries
from .score import checked_snapshot, fresh_splits, require


def held_out_rates(z, val, test, blocks, samples, device, target=FAR):
    """Calibrate within each draw, then score other identities at the same threshold."""
    targets = np.array([target])
    cuts = _calibrate(z["val"], val, samples, targets)
    rates, ranking = _test_rates(z["test"], test, samples, cuts, targets)
    draws = [sample[1] for sample in samples]
    curves = {
        "tar": rates[:, 0, 0],
        "far": rates[:, 0, 1],
        "eer": eer_draws(z["test"], test, draws, device),
    }
    i, j = test["genuine"]
    same = blocks[i] == blocks[j]
    scores = _scores(z["test"], test)[1]
    accept = scores < cuts
    owner = test["index"][i]
    weights = np.stack([w for w, _, _ in draws])
    observed = draws[0]
    counts = {
        "threshold": float(np.nextafter(-cuts[0, 0], np.inf)),
        "genuine": observed[1],
        "impostors": observed[2],
        "true_accepts": round(curves["tar"][0] * observed[1]),
        "false_accepts": round(curves["far"][0] * observed[2]),
        "equal_budget_tar": ranking[0]["tar"],
        "equal_budget_false_accepts": ranking[0]["false_accepts"],
    }
    for name, mask in (("within", same), ("across", ~same)):
        n_per_id = np.bincount(owner[mask], minlength=len(observed[0]))
        require(n_per_id.min() > 0 and n_per_id.min() == n_per_id.max(), "Expected balanced blocks")
        hits = accept[:, mask].reshape(len(draws), len(n_per_id), -1)
        curves[name + "_tar"] = (hits.mean(2) * weights).sum(1) / weights.sum(1)
        counts[name + "_genuine"] = int(mask.sum())
        counts[name + "_misses"] = int((~hits[0]).sum())
    check = (same.sum() * curves["within_tar"] + (~same).sum() * curves["across_tar"]) / len(i)
    require(np.allclose(check, curves["tar"], rtol=0, atol=1e-12), "Block TAR mismatch")
    return counts, curves


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root", type=Path, default=Path("runs/face-residual-v1"))
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--data", type=Path, default=Path("data/face-long-eval-v1"))
    p.add_argument("--device", choices=("cpu", "cuda"), default="cuda")
    p.add_argument("--output", type=Path, required=True)
    args = p.parse_args()
    if args.output.exists():
        raise FileExistsError(args.output)
    torch.set_num_threads(2)
    rows = checkpoints(args.root, Path("data/face-pilot-v1"), args.seed)
    epochs = rows[0][2]["config"]["train"]["epochs"]
    for _, path, run in rows:
        checked_snapshot(path, run, epochs)
    data = fresh_splits(args.data)
    val, test = (_split(data[k].labels) for k in ("val", "test"))
    blocks = np.asarray([int(p.stem) // 18 for p in data["test"].paths])
    samples = _paired_draws(val, test, 1000, 101)
    results = {}
    for m, path, run in rows:
        net = inference_model(checked_snapshot(path, run, epochs)).to(args.device)
        z = {}
        for name, ds in data.items():
            z[name], labels = extract(net, ds, args.device, 128)
            require(labels.tolist() == ds.labels, "Unexpected image order")
        del net
        results[m] = held_out_rates(z, val, test, blocks, samples, args.device)
        print(f"Scored {m} on the existing 500+500 study", flush=True)
    metrics, contrasts = summaries(results, args.seed, epochs)
    args.output.mkdir(parents=True, exist_ok=False)
    for name, table in (("metrics", metrics), ("contrasts", contrasts)):
        with (args.output / f"{name}.csv").open("x", encoding="utf-8", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=list(table[0]), lineterminator="\n")
            writer.writeheader()
            writer.writerows(table)


if __name__ == "__main__":
    main()
