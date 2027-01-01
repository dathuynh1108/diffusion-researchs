"""Frozen, image-only low-FMR verification across real cameras on MUCT."""

import argparse
import csv
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from ..reviews.teacher_study.analysis.compact_head import CompactHead
from ..reviews.teacher_study.analysis.compact_teacher import references
from . import (
    camera_controls,
    camera_extract,
    camera_scores,
    image_train,
    metric_head,
    metric_study,
)

FROZEN = ("graph", "pca", "wccn", "shuffle", "full")


def _panel(encoder, seed, original, work):
    if encoder == "mobile":
        panel = camera_extract.checked(work / "muct", "mobile")
    else:
        folder = f"seed-{seed}"
        path = work / "a0" / (folder + ".npy")
        with (work / "a0" / "audit.csv").open(encoding="utf-8") as f:
            (record,) = [r for r in csv.DictReader(f) if int(r["seed"]) == seed]
        if record["vectors"] != image_train.sha(path) or record[
            "checkpoint"
        ] != image_train.sha(original / "results" / folder / "A0" / "final.pt"):
            raise ValueError("Mismatched camera vectors or A0")
        panel = np.load(path, allow_pickle=False)
    if panel.shape != (276, 2, 5, 512):
        raise ValueError("Unexpected camera panel")
    return panel


def _heads(encoder, seed, original, metric, work):
    if encoder == "mobile":
        x = np.load(work / "fit-mobile.npy", allow_pickle=False)
        fitted = metric_head.fit([x])
        heads = {k: fitted[k] for k in FROZEN}
    else:
        folder = f"seed-{seed}"
        x = np.load(original / "fit" / (folder + ".npy"), allow_pickle=False)
        stored = metric / "output" / "fresh" / "heads" / folder
        heads = {k: CompactHead.load(stored / (k + ".npz")) for k in FROZEN}
        # Check the fitted head against the published seed-specific projection.
        ref = metric_head.fit([x])["graph"]
        actual = heads["graph"]
        if not np.allclose(
            ref.matrix @ ref.matrix.T,
            actual.matrix @ actual.matrix.T,
            rtol=0,
            atol=1e-5,
        ) or not np.allclose(ref.offset, actual.offset, rtol=0, atol=1e-6):
            raise ValueError("Wrong graph projection")
    if x.shape != (1400, 32, 512):
        raise ValueError("Unexpected input panel")
    _, matrix, center = next(
        r for r in references([x.astype(float)], 128) if r[0] == "lda1"
    )
    heads["lda1"] = CompactHead(matrix, center)
    heads.update(camera_controls.controls(x, heads["pca"]))
    return heads


def _points(seed, method, cuts, scores, n):
    for name, k in zip(camera_scores.STRATA, (5, 20, 25), strict=True):
        row = {m: v[0] for m, v in scores[name].items()}
        pos = n * k
        neg = n * (n - 1) * k
        yield {
            "seed": seed,
            "method": method,
            "stratum": name,
            "genuine": pos,
            "impostors": neg,
            "budget": neg // 1000,
            "cut": cuts[0],
            "tp": round(row["tar"] * pos),
            "fa": round(row["fmr"] * neg),
            "roc_tp": round(row["roc"] * pos),
            **row,
        }


def _summaries(runs):
    def stack(method):
        return np.array(
            [
                [
                    [scores[k][m] for m in camera_scores.MEASURES]
                    for k in (*camera_scores.STRATA, "cross_minus_same")
                ]
                for scores in runs[method]
            ]
        )

    ref = stack("graph")
    for other in runs:
        if other == "graph":
            continue
        delta = ref - stack(other)
        mean = delta.mean(0)
        primary = mean[:2, 0]
        radius = np.quantile(np.abs(primary[:, 1:] - primary[:, :1]).max(0), 0.95)
        for i, name in enumerate((*camera_scores.STRATA, "cross_minus_same")):
            for j, metric in enumerate(camera_scores.MEASURES):
                point = mean[i, j, 0]
                lo, hi = np.quantile(mean[i, j, 1:], (0.025, 0.975))
                both = other == "wccn" and j == 0 and i < 2
                yield {
                    "left": "graph",
                    "right": other,
                    "stratum": name,
                    "metric": metric,
                    "delta": point,
                    "lo": lo,
                    "hi": hi,
                    "sim_lo": point - radius if both else "",
                    "sim_hi": point + radius if both else "",
                    "positive": int((delta[:, i, j, 0] > 0).sum()),
                    "models": len(delta),
                }


def run(encoder, original, metric, work, out, heads_only=False):
    if out.exists():
        raise FileExistsError(out)
    runs = {}
    rows = []
    seeds = image_train.SEEDS if encoder == "a0" else ("mobile",)
    out.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=out.parent) as temp:
        stage = Path(temp)
        for seed in seeds:
            heads = _heads(encoder, seed, original, metric, work)
            if heads_only:
                for name, head in heads.items():
                    head.save(stage / f"{seed}-{name}.npz")
                continue
            panel = _panel(encoder, seed, original, work)
            for method, head in {"raw": None, **heads}.items():
                if head is not None:
                    path = stage / f"{seed}-{method}.npz"
                    head.save(path)
                    vectors = CompactHead.load(path).encode(panel)
                else:
                    vectors = panel
                val, test = camera_scores.split(vectors)
                cut, scores = camera_scores.evaluate(val, test)
                rows.extend(_points(seed, method, cut, scores, len(test)))
                runs.setdefault(method, []).append(scores)
                print(
                    seed,
                    method,
                    *(
                        round(100 * scores[k]["tar"][0], 3)
                        for k in camera_scores.STRATA
                    ),
                    flush=True,
                )
        if not heads_only:
            metric_study._save(stage / "points.csv", rows)
            metric_study._save(stage / "contrasts.csv", list(_summaries(runs)))
        stage.rename(out)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--heads-only", action="store_true", help="Fit projections without loading MUCT"
    )
    parser.add_argument("--encoder", choices=("a0", "mobile"), required=True)
    for key in ("original", "metric", "work", "out"):
        parser.add_argument("--" + key, type=Path, required=True)
    run(**vars(parser.parse_args()))
