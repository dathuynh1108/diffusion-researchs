"""Independent point-estimate check of a fixed residual or positive benchmark.

Run from the repository root. The JSON report contains only aggregate counts and checks.
No model selection, resampling, or export of pair indices and embeddings.
"""

import argparse
import csv
import json
import math
from pathlib import Path

import numpy as np
import torch

from face.artifacts import inference_model
from face.evaluate import extract
from face.studies.residual_eval import checkpoints
from face.studies.score import checked_snapshot, fresh_splits, require

METHODS = ("A0", "Residual", "Cosine")
CONTRASTS = (("Residual", "A0"), ("Residual", "Cosine"), ("Cosine", "A0"))
FAR = 0.001


def pairs(net, ds, device, identities=500):
    z, y = extract(net, ds, device, 128)
    require(y.tolist() == ds.labels and len(y) == identities * 10, "Unexpected image order or size")
    x = z.detach().cpu().numpy().astype(np.float64)
    lengths = np.linalg.norm(x, axis=1, keepdims=True)
    require(np.isfinite(lengths).all() and (lengths > 0).all(), "Invalid feature norm")
    x /= lengths
    scores = x @ x.T
    np.clip(scores, -1, 1, out=scores)
    _, labels = np.unique(y.numpy(), return_inverse=True)
    labels = labels.ravel()
    upper = np.triu(np.ones(scores.shape, dtype=bool), k=1)
    same = labels[:, None] == labels[None, :]
    i, j = np.nonzero(upper & same)
    blocks = np.array([int(p.stem) // 18 for p in ds.paths])
    within = blocks[i] == blocks[j]
    owner = labels[i]
    impostors = scores[upper & ~same]
    require(
        len(i) == 45 * identities and len(impostors) == 50 * identities * (identities - 1),
        "Unexpected pair counts",
    )
    require(
        np.all(np.bincount(owner) == 45)
        and np.all(np.bincount(owner[within], minlength=identities) == 8),
        "Unbalanced genuine pairs",
    )
    return scores[i, j], impostors, within, owner


def threshold(impostors):
    # The (budget + 1)-th highest impostor is excluded, along with all its ties.
    budget = math.floor(FAR * len(impostors))
    k = len(impostors) - budget - 1
    boundary = np.partition(impostors, k)[k]
    cut = np.nextafter(boundary, np.inf)
    n_accepted = int(np.count_nonzero(impostors >= cut))
    require(n_accepted <= budget < np.count_nonzero(impostors >= boundary), "Invalid cutoff")
    return cut, n_accepted


def equal_error(genuine, impostors):
    """Interpolate immediately before and after each tied genuine score."""
    pos = np.sort(genuine)
    neg = np.sort(impostors)
    values = np.unique(pos)[::-1]
    cuts = np.column_stack((np.nextafter(values, np.inf), values)).ravel()
    far = np.r_[0, 1 - np.searchsorted(neg, cuts) / len(neg), 1]
    frr = np.r_[1, np.searchsorted(pos, cuts) / len(pos), 0]
    return float(np.interp(0, far - frr, far))


def decisions(genuine, impostors, within, cut):
    hits = genuine >= cut
    fa = set(np.flatnonzero(impostors >= cut).tolist())
    counts = {
        "genuine": len(genuine),
        "impostors": len(impostors),
        "true_accepts": int(hits.sum()),
        "false_accepts": len(fa),
    }
    for group, mask in (("within", within), ("across", ~within)):
        counts[group + "_genuine"] = int(mask.sum())
        counts[group + "_misses"] = int((~hits & mask).sum())
    return hits, fa, counts


def check_row(row, calibrated, roc, cut, epoch, seed, eer):
    require(
        int(row["seed"]) == seed and int(row["epoch"]) == epoch and float(row["target_far"]) == FAR,
        "Benchmark configuration mismatch",
    )
    for key, n in {**calibrated, "equal_budget_false_accepts": roc["false_accepts"]}.items():
        require(int(row[key]) == n, f"{row['method']} count mismatch for {key}")
    rates = {
        "eer": eer,
        "tar": calibrated["true_accepts"] / calibrated["genuine"],
        "far": calibrated["false_accepts"] / calibrated["impostors"],
        "equal_budget_tar": roc["true_accepts"] / roc["genuine"],
        "threshold": float(cut),
    }
    for group in ("within", "across"):
        rates[group + "_tar"] = 1 - calibrated[group + "_misses"] / calibrated[group + "_genuine"]
    for key, value in rates.items():
        require(abs(float(row[key]) - value) <= 1e-12, f"{row['method']} mismatch for {key}")


def compare(current, base, within, owner):
    hits, fa, _ = current
    old_hits, old_fa, _ = base
    n = int(owner.max()) + 1
    out = {"new_false_accepts": len(fa - old_fa), "resolved_false_accepts": len(old_fa - fa)}
    for group, mask in (("all", np.ones_like(within)), ("within", within), ("across", ~within)):
        fixed = hits & ~old_hits & mask
        lost = ~hits & old_hits & mask
        d = np.bincount(owner[fixed], minlength=n) - np.bincount(owner[lost], minlength=n)
        out[group] = {
            "fixed": int(fixed.sum()),
            "lost": int(lost.sum()),
            "ids_better": int((d > 0).sum()),
            "ids_equal": int((d == 0).sum()),
            "ids_worse": int((d < 0).sum()),
        }
    return out


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root", type=Path, default=Path("runs/face-residual-v1"))
    p.add_argument("--data", type=Path, default=Path("data/face-long-eval-v1"))
    p.add_argument(
        "--positive-panel", choices=("prior", "confirm"), help="Check the 77-epoch study"
    )
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--device", choices=["cpu", "cuda"], default="cuda")
    args = p.parse_args()
    if args.output.exists():
        raise FileExistsError(args.output)
    audit = {"seed": args.seed, "checks": [], "contrasts": []}
    torch.set_num_threads(2)
    subdir = args.positive_panel or "benchmark"
    with (args.root / subdir / "metrics.csv").open(encoding="utf-8", newline="") as f:
        records = list(csv.DictReader(f))
    table = {r["method"]: r for r in records}
    if args.positive_panel:
        from . import positive_eval as study

        require(all(r["panel"] == subdir for r in records), "Panel mismatch")
        methods, contrasts, n = study.ARMS, study.PAIRS, study.PANEL_SIZES[subdir]
        rows, provenance = study.checkpoints(args.root, args.seed)
        manifest = study.read(args.root / subdir / "metadata.json")
        require(all(manifest[k] == v for k, v in provenance.items()), "Changed checkpoints")
        data = study.load_panel(subdir)
        audit["panel"] = subdir
    else:
        methods, contrasts, n = METHODS, CONTRASTS, 500
        rows = checkpoints(args.root, Path("data/face-pilot-v1"), args.seed)
        data = fresh_splits(args.data)
    require(len(records) == len(methods) and set(table) == set(methods), "Unexpected rows")
    decisions_by_rule = {"calibrated": {}, "equal_budget": {}}
    reference = None
    for name, path, run in rows:
        epoch = run["config"]["train"]["epochs"]
        net = inference_model(checked_snapshot(path, run, epoch)).to(args.device)
        cut, val_fa = threshold(pairs(net, data["val"], args.device, n)[1])
        genuine, impostors, within, owner = pairs(net, data["test"], args.device, n)
        del net
        if reference is None:
            reference = (within, owner)
        require(
            np.array_equal(reference[0], within) and np.array_equal(reference[1], owner),
            "Inconsistent test pair ordering",
        )
        # First score the validation-calibrated rule. Test ROC is diagnostic only.
        calibrated = decisions(genuine, impostors, within, cut)
        roc_cut, _ = threshold(impostors)
        roc = decisions(genuine, impostors, within, roc_cut)
        eer = equal_error(genuine, impostors)
        del impostors
        check_row(table[name], calibrated[2], roc[2], cut, epoch, args.seed, eer)
        decisions_by_rule["calibrated"][name] = calibrated
        decisions_by_rule["equal_budget"][name] = roc
        audit["checks"].append(
            {
                "method": name,
                "csv_match": True,
                "validation_fa": val_fa,
                "calibrated": calibrated[2],
                "equal_budget": roc[2],
            }
        )
        print(f"Verified {name} point estimates", flush=True)
    for rule, models in decisions_by_rule.items():
        for method, base in contrasts:
            audit["contrasts"].append(
                {
                    "rule": rule,
                    "method": method,
                    "control": base,
                    **compare(models[method], models[base], *reference),
                }
            )
    args.output.parent.mkdir(exist_ok=True, parents=True)
    with args.output.open("x", encoding="utf-8", newline="\n") as f:
        json.dump(audit, f, indent=2)
        f.write("\n")


if __name__ == "__main__":
    main()
