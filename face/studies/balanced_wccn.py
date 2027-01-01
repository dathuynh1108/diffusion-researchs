"""Supplementary paired comparison with a validation-tuned WCCN at fixed PCA width.

Intervals condition on the common selected alpha and the four trained seeds.
All log-TAR values and differences are fractions.
"""

import argparse
import csv
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from ..reviews.teacher_study.analysis.compact_head import CompactHead
from . import balanced_scores as bs
from . import balanced_study, image_train, image_verify, metric_head, metric_study

ALPHAS = (0, 0.01, 0.03, 0.1, 0.3, 1, 3, 10, np.inf)
STRATA = ("same", "cross", "all")


def candidates(x, pca):
    """Use the stored PCA basis and normalize W by its full-space trace."""
    axes = pca.matrix.astype(np.float64)
    d = len(axes)
    within = np.zeros((d, d))
    for start in range(0, len(x), 64):
        z = x[start : start + 64].astype(np.float64)
        norms = np.linalg.norm(z, axis=2, keepdims=True)
        if not np.allclose(norms, 1, rtol=0, atol=1e-6):
            raise ValueError("Expected unit training embeddings")
        within += metric_head._within(z / norms)
    block = axes.T @ metric_head._unit_trace(within) @ axes
    values, basis = np.linalg.eigh((block + block.T) / 2)
    if values.min() <= 0:
        raise ValueError("Full whitening requires positive projected variance")
    heads = {0: pca}
    for alpha in ALPHAS[1:]:
        # The scalar factor in the infinite-alpha limit cancels under cosine.
        scales = (values if np.isinf(alpha) else 1 + alpha * d * values) ** -0.5
        heads[alpha] = CompactHead(axes @ ((basis * scales) @ basis.T), pca.offset)
    return heads


def _split(path, name):
    with np.load(path, allow_pickle=False) as data:
        if sorted(data.files) != ["test", "val"]:
            raise ValueError("Expected only validation and test embeddings")
        x = data[name]
    if (
        x.dtype != np.float32
        or x.shape != (1000, 8, 512)
        or not np.allclose(np.linalg.norm(x, axis=-1), 1, atol=1e-6, rtol=0)
    ):
        raise ValueError("Invalid balanced panel")
    return x


def _inputs(original, work, seed):
    path = work / "balanced" / f"seed-{seed}.npz"
    with (path.parent / "audit.csv").open(encoding="utf-8") as stream:
        (row,) = (r for r in csv.DictReader(stream) if int(r["seed"]) == seed)
    checkpoint = original / "results" / f"seed-{seed}" / "A0" / "final.pt"
    if row["vectors"] != image_train.sha(path) or row["checkpoint"] != image_train.sha(
        checkpoint
    ):
        raise ValueError("Mismatched panel or A0 checkpoint")
    x = np.load(original / "fit" / f"seed-{seed}.npy", allow_pickle=False)
    pca = CompactHead.load(work / "score-a0" / f"{seed}-pca.npz")
    if (
        x.shape != (1400, 32, 512)
        or x.dtype != np.float32
        or pca.matrix.shape != (512, 128)
    ):
        raise ValueError("Unexpected training panel or PCA width")
    return path, candidates(x, pca)


def _select(scores):
    # [seed, alpha, stratum] with all = 4/28 same + 24/28 cross.
    means = scores.mean(0)
    if not np.isfinite(means).all():
        raise ValueError("Nonfinite validation score")
    return ALPHAS[np.argmax(means[:, -1])]


def _validate(inputs, work, weights):
    with (work / "mixture" / "points.csv").open(encoding="utf-8") as f:
        old = {
            int(r["seed"]): [float(r["log_" + s]) for s in STRATA]
            for r in csv.DictReader(f)
            if r["split"] == "val" and r["method"] == "wccn"
        }
    scores = []
    for seed, (path, heads) in inputs.items():
        x = _split(path, "val")
        current = []
        for alpha in ALPHAS:
            log = bs.measure(heads[alpha].encode(x), weights[:1])["log"][:, 0]
            current.append([*log, bs.mix(log, bs.CROSS_FRACTION)])
        observed = current[ALPHAS.index(0.1)]
        if not np.allclose(observed, old[seed], atol=1e-5, rtol=0):
            raise ArithmeticError(f"WCCN validation replay failed for seed {seed}")
        scores.append(current)
    scores = np.asarray(scores)
    selected = _select(scores)
    rows = []
    for seed, grid in zip((*inputs, "mean"), (*scores, scores.mean(0)), strict=True):
        for alpha, values in zip(ALPHAS, grid, strict=True):
            rows.append(
                {
                    "seed": seed,
                    "alpha": alpha,
                    "selected": alpha == selected,
                    **dict(zip(("log_" + s for s in STRATA), values, strict=True)),
                }
            )
    return selected, rows


def _compare(graph, wccn, alpha):
    # [seed, stratum, point followed by paired bootstrap draws]
    def strata(scores):
        same, cross = scores.swapaxes(0, 1)
        return bs.mix((same, cross), bs.CROSS_FRACTION), same, cross

    for name, left, right in zip(
        ("all", "same", "cross"), strata(graph), strata(wccn), strict=True
    ):
        delta = left - right
        draws = delta.mean(0)
        yield {
            "alpha": alpha,
            "stratum": name,
            "graph_log_tar": left[:, 0].mean(),
            "wccn_log_tar": right[:, 0].mean(),
            "delta": draws[0],
            **balanced_study._interval(draws),
            "positive": int((delta[:, 0] > 0).sum()),
            "reps": len(draws) - 1,
        }


def run(original: Path, work: Path, out: Path):
    if out.exists():
        raise FileExistsError(out)
    v, t = image_verify._draws(1000, 1000, 1000, 7845, 8)
    inputs = {s: _inputs(original, work, s) for s in image_train.SEEDS}
    selected, val_rows = _validate(inputs, work, v)
    print("Selected WCCN alpha", selected, flush=True)
    graph_scores, tuned_scores = [], []
    for seed, (path, heads) in inputs.items():
        val, test = _split(path, "val"), _split(path, "test")
        graph = CompactHead.load(work / "score-a0" / f"{seed}-graph.npz")
        for head, results in ((graph, graph_scores), (heads[selected], tuned_scores)):
            cuts = bs.measure(head.encode(val), v)["threshold"]
            results.append(bs.measure(head.encode(test), t, cuts)["log"])
    contrasts = list(_compare(np.stack(graph_scores), np.stack(tuned_scores), selected))
    out.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=out.parent, prefix=".wccn-") as tmp:
        stage = Path(tmp)
        metric_study._save(stage / "val.csv", val_rows)
        metric_study._save(stage / "test.csv", contrasts)
        stage.rename(out)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("original", "work", "out"):
        parser.add_argument("--" + key, type=Path, required=True)
    run(**vars(parser.parse_args()))
