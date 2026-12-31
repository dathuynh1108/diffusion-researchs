"""Independent panel check of the conditional reference rule at fixed and matched FAR."""

import argparse
import csv
import hashlib
from pathlib import Path

import numpy as np

from .connectivity_data import CHECKPOINT_SHA256
from .connectivity_eval import _write
from .path_audit import POOLS, scores
from .positive_eval import _digest
from .routing import METHODS, decision, support
from .score import read, require
from .support_replication import sign_tests

GATE = 0.5254714114018662
SEED = 5703
CUTOFF_HASH = "5b73e36ee5d6a99f24599fbba9a8f04dd6951233221e10e6a2ef55dc31710e00"


def matched_accept(score, routed, direct, impostor):
    """Use evaluation impostors only in the separate, descriptive ROC diagnostic."""
    eligible = routed & impostor
    negatives = score[eligible]
    if not len(negatives):
        return direct.copy()
    budget = int(direct[eligible].sum())
    if budget == len(negatives):
        return routed | direct
    boundary = -np.partition(-negatives, budget)[budget]
    return np.where(routed, score > boundary, direct)


def decisions(rows):
    contrasts = []
    for pool in ("covered", "half"):
        points = {}
        for name in ("cosine", "centroid", "h3_sym"):
            selected = sorted(
                [r for r in rows if r["pool"] == pool and r["method"] == name],
                key=lambda r: r["panel"],
            )
            require(
                [r["panel"] for r in selected] == list(range(1, 11)), "Missing or duplicate panel"
            )
            points[name] = np.array([r["matched_true_accepts"] / r["genuine"] for r in selected])
        for name in ("cosine", "centroid"):
            contrasts.append(({"pool": pool, "control": name}, points["h3_sym"] - points[name]))
    return sign_tests(contrasts)


def read_data(root, cutoffs):
    meta = read(root / "metadata.json")
    path = root / "embeddings.npy"
    require(
        meta["checkpoint_sha256"] == CHECKPOINT_SHA256
        and meta["embeddings_sha256"] == _digest(path)
        and (meta["first_id"], meta["last_id"]) == (8000, 9599)
        and (meta["identities_checked"], meta["unique_images_checked"]) == (9600, 172800),
        "Check the private routing data",
    )
    views = np.load(path, allow_pickle=False)
    require(
        views.shape == (1600, 20, 512)
        and views.dtype == np.float32
        and hashlib.sha256(views).hexdigest() == meta["sha256"]
        and np.all(np.abs(np.linalg.norm(views, axis=-1) - 1) < 1e-5),
        "Invalid reference or query features",
    )
    require(
        hashlib.sha256(cutoffs.read_bytes().replace(b"\r\n", b"\n")).hexdigest() == CUTOFF_HASH,
        "Changed part 4 calibration",
    )
    with cutoffs.open(encoding="utf-8") as f:
        thresholds = {
            r["method"]: float(r["threshold"]) for r in csv.DictReader(f) if r["pool"] == "covered"
        }
    return views, thresholds


def measure(views, thresholds, *, methods=METHODS, scorer=scores):
    rows = []
    labels = np.repeat(np.arange(80), 12)
    diff = labels[:, None] != labels
    same = ~diff & ~np.eye(len(labels), dtype=bool)
    panels = np.random.default_rng(SEED).permutation(1600).reshape(10, 160)
    for index, panel in enumerate(panels, 1):
        q = views[panel[:80], :12].reshape(-1, 512).astype(np.float64)
        for pool in POOLS:
            people = {
                "covered": panel[:80],
                "half": np.r_[panel[:40], panel[120:]],
                "external": panel[80:],
            }[pool]
            ref = views[people, 12:].reshape(-1, 512).astype(np.float64)
            use = support(q, ref) >= GATE
            routed = use[:, None] & use[None, :]
            values, _ = scorer(q, ref)
            direct = values["cosine"] >= thresholds["cosine"]
            for name in methods:
                score = values[name]
                fixed = decision(use, score >= thresholds[name], direct, same, diff, True)
                if name == "cosine":
                    fixed["using_gallery_genuine"] = fixed["using_gallery_impostor"] = 0
                matched = (
                    direct if name == "cosine" else matched_accept(score, routed, direct, diff)
                )
                fa = int((matched & diff).sum())
                require(fa <= int((direct & diff).sum()), "Exceeded budget")
                rows.append(
                    {
                        "panel": index,
                        "pool": pool,
                        "method": name,
                        "passes": int(use.sum()),
                        "endpoints": len(q),
                        **fixed,
                        "matched_true_accepts": int((matched & same).sum()),
                        "matched_false_accepts": fa,
                    }
                )
        print(f"Scored disjoint panel {index}/10", flush=True)
    return rows


def aggregate(rows, methods=METHODS):
    for pool in POOLS:
        for method in methods:
            group = [r for r in rows if r["pool"] == pool and r["method"] == method]
            totals = {
                k: sum(row[k] for row in group)
                for k in group[0]
                if k not in ("panel", "method", "pool")
            }
            yield {
                "pool": pool,
                "method": method,
                **totals,
                "tar": totals["accepted_genuine"] / totals["genuine"],
                "far": totals["accepted_impostor"] / totals["impostor"],
                "matched_tar": totals["matched_true_accepts"] / totals["genuine"],
                "matched_far": totals["matched_false_accepts"] / totals["impostor"],
            }


def run(root, cutoffs, output):
    if output.exists():
        raise FileExistsError(output)
    rows = measure(*read_data(root, cutoffs))
    result = decisions(rows)
    output.mkdir(parents=True)
    _write(output / "panels.csv", rows)
    _write(output / "rates.csv", list(aggregate(rows)))
    _write(output / "primary.csv", result)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root", type=Path, default=Path("runs/face-review-v1/routing_data"))
    p.add_argument(
        "--cutoffs", type=Path, default=Path("face/reviews/intervention/paths/rates.csv")
    )
    p.add_argument("--output", type=Path, default=Path("runs/face-review-v1/routing_replication"))
    run(**vars(p.parse_args()))


if __name__ == "__main__":
    main()
