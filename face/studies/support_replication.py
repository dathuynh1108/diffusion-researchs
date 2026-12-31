"""Disjoint internal replication of the one-slot intervention in REPLICATION_PLAN.md."""

import argparse
import csv
import math
import random
from pathlib import Path

import numpy as np
import torch

from ..artifacts import inference_model, write_json
from . import connectivity_data as data
from . import prepare_eval as prior
from .connectivity_eval import _write
from .path_audit import METHODS, POOLS, scores
from .positive_eval import _digest
from .score import checked_snapshot, read, require
from .support_swap import SEED, evaluate_panels


def subjects(ids):
    order = list(range(2000, 4000))
    random.Random(prior.SEED).shuffle(order)
    expected = set(range(2000)) | set(order[:1000]) | set(range(4000, 8000))
    require(ids == {str(i) for i in expected}, "Inventory does not match the archived draws")
    return sorted(order[1000:])


def encode(folder, model_path, device):
    ids, pixels = data.confirm._prior_inventory(
        folder / "face-pilot-v1", folder / "face-long-eval-v1"
    )
    data._external(folder / "face-confirm-v1", ids, pixels)
    archives = folder / "digiface1m" / "archives"
    seen = data._fresh(archives / data.ARCHIVE, ids, pixels)
    require(
        seen.digest.hexdigest()
        == "ba93801cf5e7d01b6117216c2207e7174b1ecd5d8b09633ab1c5284d6bfe925a",
        "Different discovery images",
    )
    del seen
    people = subjects(ids)
    require(len(pixels) == 120800, "Incomplete prior RGB inventory")
    panel = data.read_views(archives / prior.ARCHIVE, ids, pixels, people, prior.SHA256)
    require(len(ids) == 8000 and len(pixels) == 140800, "Incomplete joint inventory")
    require(_digest(model_path) == data.CHECKPOINT_SHA256, "Wrong ArcFace endpoint")
    run = read(model_path.with_name("run.json"))
    net = inference_model(checked_snapshot(model_path, run, 77)).to(device)
    views, meta = data._encode(net, panel, people, 20, device, 128)
    meta.update(
        source_sha256=prior.SHA256,
        checkpoint_sha256=data.CHECKPOINT_SHA256,
        prior_split_seed=prior.SEED,
        view_seed=data.SEED,
        panel_seed=SEED,
        identities_checked=len(ids),
        unique_images_checked=len(pixels),
        device=torch.cuda.get_device_name() if device == "cuda" else device,
        torch=str(torch.__version__),
        numpy=np.__version__,
    )
    return views, meta


def decisions(rows):
    values = {}
    for key in ("h3", "h3_flat"):
        selected = [r for r in rows if r["method"] == key]
        require([r["panel"] for r in selected] == list(range(1, 11)), "Missing or duplicate panel")
        values[key] = np.array([r["absent_excess_loss"] for r in selected])
    raw, flat = values["h3"], values["h3_flat"]
    return sign_tests(
        [
            ({"contrast": "raw_harm"}, raw),
            ({"contrast": "harm_reduction"}, raw - flat),
            ({"contrast": "residual_harm"}, flat),
        ]
    )


def sign_tests(contrasts):
    """One-sided exact sign tests with Holm adjustment within a planned family."""
    result = []
    for keys, d in contrasts:
        # Compute signs from the discrete count differences. Avoid numerical nonzeros
        # if two methods have exactly the same number of wins and ties in a panel.
        d = np.where(np.abs(d) < 1e-12, 0, d)
        m = int(np.count_nonzero(d))
        w = int(np.count_nonzero(d > 0))
        p = sum(math.comb(m, k) for k in range(w, m + 1)) / 2**m
        result.append(
            {
                **keys,
                "mean": float(d.mean()),
                "positive": w,
                "negative": m - w,
                "ties": len(d) - m,
                "p": p,
            }
        )
    previous = 0
    for mult, row in zip(
        range(len(result), 0, -1), sorted(result, key=lambda r: r["p"]), strict=True
    ):
        previous = max(previous, min(1, row["p"] * mult))
        row["holm"] = previous
    return result


def verify(views, panels, cutoffs):
    with cutoffs.open(encoding="utf-8") as src:
        thresholds = {(r["pool"], r["method"]): float(r["threshold"]) for r in csv.DictReader(src)}
    require(len(thresholds) == len(POOLS) * len(METHODS), "Missing thresholds")
    labels = np.repeat(np.arange(80), 12)
    different = labels[:, None] != labels
    same = ~different & ~np.eye(len(labels), dtype=bool)
    rows = []
    for pool in POOLS:
        counters = {(m, t): [0, 0] for m in METHODS for t in dict.fromkeys(("covered", pool))}
        for people, other in zip(panels, np.roll(panels, -1, axis=0), strict=True):
            ref = {
                "covered": people[:80],
                "half": np.r_[people[:40], other[40:80]],
                "external": other[:80],
            }[pool]
            x = views[people[:80], :12].reshape(-1, 512).astype(np.float64)
            y = views[ref, 12:].reshape(-1, 512).astype(np.float64)
            scores_by_method, _ = scores(x, y)
            for (method, source), totals in counters.items():
                value = scores_by_method[method]
                accept = value >= thresholds[source, method]
                totals[0] += int((accept & same).sum())
                totals[1] += int((accept & different).sum())
        pos, neg = int(same.sum() * len(panels)), int(different.sum() * len(panels))
        for (method, source), (tp, fp) in counters.items():
            rows.append(
                {
                    "pool": pool,
                    "method": method,
                    "calibration": source,
                    "threshold": thresholds[source, method],
                    "true_accepts": tp,
                    "false_accepts": fp,
                    "positive": pos,
                    "negative": neg,
                    "tar": tp / pos,
                    "far": fp / neg,
                }
            )
    return rows


def run(folder, model_path, device, cutoffs, output):
    if output.exists():
        raise FileExistsError(output)
    views, meta = encode(folder, model_path, device)
    meta["calibration_sha256"] = _digest(cutoffs)
    print("Verified all 8,000 subjects and encoded the disjoint panel", flush=True)
    rows, panels = evaluate_panels(views, device)
    primary = decisions(rows)
    rates = verify(views, panels, cutoffs)
    output.mkdir(parents=True)
    write_json(output / "metadata.json", meta)
    _write(output / "support.csv", rows)
    _write(output / "primary.csv", primary)
    _write(output / "rates.csv", rates)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--folder", type=Path, default=Path("data"))
    parser.add_argument(
        "--model-path", type=Path, default=Path("runs/face-positive77-v1/A0/seed-43/last.pt")
    )
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cuda")
    parser.add_argument("--cutoffs", type=Path, default=Path("runs/face-review-v1/paths/rates.csv"))
    parser.add_argument("--output", type=Path, default=Path("runs/face-review-v1/disjoint"))
    torch.set_num_threads(2)
    run(**vars(parser.parse_args()))


if __name__ == "__main__":
    main()
