"""Epoch-30 held-out-pair risk and paired gains from adding conditional KL."""

import argparse
import csv
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import torch

from . import risk_model, risk_pairs, risk_rank

DRAWS = 1000
PREDICTORS = ("geometry", "base", "full")
SEEDS = risk_pairs.SEEDS
BATCH = risk_pairs.BATCH


def weights(owners, reps=DRAWS):
    """One resampling scheme shared by every fold, training seed and arm."""
    groups, remainder = divmod(owners, BATCH)
    if remainder or groups < 2:
        raise ValueError("Expected at least two complete groups")
    rng = np.random.default_rng(7823)
    blocks = rng.multinomial(groups, np.full(groups, 1 / groups), size=reps)
    return np.repeat(np.vstack([np.ones(groups), blocks]), BATCH, axis=1)


def _sum(values, draws):
    """First sum per owner across folds, then together within each fixed block."""
    by_block = values.sum(axis=0).reshape(-1, BATCH).sum(1)
    return draws[:, ::BATCH] @ by_block


def _risk(x, rejected, prediction, draws):
    names = ("spread", "kl", *PREDICTORS)
    scores = np.stack(
        [x[..., 0], x[..., -1], *(prediction[k] for k in PREDICTORS)], axis=-1
    )
    auc, shifted = [], []
    for s, y in zip(scores, rejected, strict=True):
        auc.append(risk_rank.auc_draws(s, y, draws))
        shifted.append(risk_rank.auc_draws(s[:, [1, -1]], np.roll(y, BATCH), draws))
    result = {f"auc_{k}": v for k, v in zip(names, np.mean(auc, axis=0).T, strict=True)}
    result["auc_shift_kl"], result["auc_shift_full"] = np.mean(shifted, axis=0).T
    for k in PREDICTORS:
        error = np.square(prediction[k] - rejected)
        result[f"brier_{k}"] = _sum(error, draws) / rejected.size
    result["auc_kl_minus_spread"] = result["auc_kl"] - result["auc_spread"]
    for k in ("auc", "brier"):
        result[f"{k}_full_minus_geometry"] = (
            result[f"{k}_full"] - result[f"{k}_geometry"]
        )
        result[f"{k}_full_minus_base"] = result[f"{k}_full"] - result[f"{k}_base"]
        result[f"{k}_base_minus_geometry"] = (
            result[f"{k}_base"] - result[f"{k}_geometry"]
        )
    return result


def _benefit(labels, prediction, draws):
    """Positive deltas indicate fewer genuine rejections with A5v2."""
    estimates, counts = {}, []
    new = labels["A5v2"]
    for grouping in ("residual", "raw"):
        mask = prediction[grouping + "_high"]
        for control in ("A3", "A0"):
            previous = labels[control]
            prefix = f"{grouping}_vs_{control}_"
            for name, take in (("high", mask), ("rest", ~mask)):
                repaired = take & previous & ~new
                broken = take & new & ~previous
                n = _sum(take, draws)
                if np.any(n == 0):
                    raise ValueError("Empty high or reference group")
                delta = (_sum(repaired, draws) - _sum(broken, draws)) / n
                estimates[prefix + name] = delta
                counts.append(
                    {
                        "grouping": grouping,
                        "control": control,
                        "group": name,
                        "pairs": int(take.sum()),
                        "fixed": int(repaired.sum()),
                        "lost": int(broken.sum()),
                        "control_rejections": int((take & previous).sum()),
                        "a5_rejections": int((take & new).sum()),
                    }
                )
            estimates[prefix + "interaction"] = (
                estimates[prefix + "high"] - estimates[prefix + "rest"]
            )
    return estimates, counts


def estimate(calibration, heldout, labels, draws):
    features = len(risk_pairs.FIELDS)
    fitted = risk_model.predict(
        calibration.reshape(-1, features),
        labels["val"]["A0"].ravel(),
        heldout.reshape(-1, features),
    )
    predictions = {k: v.reshape(heldout.shape[:2]) for k, v in fitted.items()}
    test = labels["test"]
    risk = _risk(heldout, test["A0"], predictions, draws)
    differences, counts = _benefit(test, predictions, draws)
    return {**risk, **differences}, counts


def summaries(rows):
    if set(rows) != set(SEEDS):
        raise ValueError("Expected all paired seeds")
    for key in rows[SEEDS[0]]:
        values = np.stack([rows[s][key] for s in SEEDS])
        if not np.isfinite(values).all():
            raise ValueError("Nonfinite statistic")
        for seed, x in [*zip(SEEDS, values, strict=True), ("mean", values.mean(0))]:
            lo, hi = np.quantile(x[1:], [0.025, 0.975])
            yield {
                "metric": key,
                "seed": seed,
                "value": x[0],
                "ci95_low": lo,
                "ci95_high": hi,
                "positive_seeds": int((values[:, 0] > 0).sum())
                if seed == "mean"
                else "",
                "draws": len(x) - 1,
            }


def _save(path, rows):
    with path.open("x", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def run(root, fork, reports, panel, out):
    if out.exists():
        raise FileExistsError(out)
    splits = {
        s: risk_pairs.allocation(*risk_pairs.PANELS[panel], s)
        for s in risk_pairs.SPLITS
    }
    draws = weights(len(splits["test"][0]))
    results, counts = {}, []
    for seed in SEEDS:
        labels = risk_pairs.readouts(root, reports, panel, seed)
        design = {}
        for split, indices in splits.items():
            x = risk_pairs.load(fork / panel / f"seed-{seed}.npz", split, panel)
            design[split] = risk_pairs.design(x, indices)
        results[seed], discordant = estimate(
            design["val"], design["test"], labels, draws
        )
        counts.extend(dict(panel=panel, seed=seed, **r) for r in discordant)
        print("Scored", panel, seed, flush=True)
    out.parent.mkdir(exist_ok=True, parents=True)
    with TemporaryDirectory(dir=out.parent) as temp:
        stage = Path(temp)
        _save(
            stage / "metrics.csv",
            [dict(panel=panel, **row) for row in summaries(results)],
        )
        _save(stage / "pairs.csv", counts)
        stage.rename(out)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("root", "fork", "reports", "out"):
        parser.add_argument("--" + key, type=Path, required=True)
    parser.add_argument("--panel", choices=risk_pairs.PANELS, required=True)
    torch.set_num_threads(1)
    run(**vars(parser.parse_args()))
