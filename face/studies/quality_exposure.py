"""Exploratory positive-source contrast, with extra-photo negatives held fixed.

The four seen cohorts partition each owner's 32 training views. All five heads
share the same graph and negative gradient. This is the extra-negative simple
effect, not the two-source marginal effect in QUALITY_PLAN.
"""

import argparse
import csv
from pathlib import Path

import numpy as np

from . import image_train, image_verify, metric_study, quality_loss, quality_study


def cohorts(owners):
    """Return [cohort, owner, slot] from interleaved rank × block training data."""
    ranks = np.broadcast_to(np.arange(8), (owners, 4, 8))
    shuffled = np.random.default_rng(7889).permuted(ranks, axis=2)
    slots = 4 * shuffled + np.arange(4)[None, :, None]
    paired = slots.reshape(owners, 4, 4, 2)  # owner, block, cohort, draw
    return paired.transpose(2, 0, 3, 1).reshape(4, owners, 8)


def positive(z):
    """Replay the global lowest fifth, skipping negative mining for seen views."""
    pairs = quality_loss._positives(z)
    k = max(1, len(pairs.value) // 5)
    hard = pairs.take(np.argpartition(pairs.value, k - 1)[:k])
    grad = z.reshape(-1, z.shape[-1]).T @ quality_loss.derivative(z, hard)
    return grad, {"cosine_mean": pairs.value.mean(), "bottom20_mean": hard.value.mean()}


def fit(graph, train, photo, indices):
    extra = graph.encode(photo)
    _, negative = quality_loss.components(extra)
    rows = np.arange(len(train))[:, None]
    for group in range(5):
        name = f"seen{group}" if group else "extra"
        z = graph.encode(train[rows, indices[group - 1]]) if group else extra
        p, stats = positive(image_verify._panel(z, 8))
        residual = quality_loss.update(p - negative)
        yield name, quality_loss.merge(graph, residual), stats


def training(runs, seed):
    with (runs / "quality/models/fit.csv").open() as f:
        (row,) = (r for r in csv.DictReader(f) if int(r["seed"]) == seed)
    train = runs / "graph_full/fit" / f"seed-{seed}.npy"
    photo = runs / "metric/photo" / f"seed-{seed}.npz"
    if image_train.sha(train) != row["train"] or image_train.sha(photo) != row["photo"]:
        raise ValueError("Changed fitting vectors")
    with np.load(photo, allow_pickle=False) as archive:
        extra = archive["photo"]
    seen = np.load(train, allow_pickle=False)
    if seen.shape != (1400, 32, 512) or extra.shape != (1400, 8, 512):
        raise ValueError("Unexpected exposure layout")
    return seen, extra


def evaluate(runs, seed, panel, heads):
    val, test = quality_study.panel_data(runs, panel, seed)
    weights = tuple(np.ones((1, len(x)), dtype=np.int64) for x in (val, test))
    for name, head in heads.items():
        point, _ = quality_study.measure(head.encode(val), head.encode(test), weights)
        yield dict(panel=panel, seed=seed, positive=name, **point)


def effects(scores):
    for panel in quality_study.RNG:
        rows = {
            (r["seed"], r["positive"]): r["log_tar"]
            for r in scores
            if r["panel"] == panel
        }
        for k in range(1, 5):
            group = f"seen{k}"
            delta = np.array(
                [rows[s, "extra"] - rows[s, group] for s in image_train.SEEDS]
            )
            yield {
                "panel": panel,
                "seen": group,
                "extra_minus_seen": delta.mean(),
                "positive_seeds": int((delta > 0).sum()),
            }


def run(runs, out):
    if out.exists():
        raise FileExistsError(out)
    indices = cohorts(1400)
    audit, scores = [], []
    for seed in image_train.SEEDS:
        graph = quality_study.head(runs, seed, "graph")
        heads = {}
        for name, head, stats in fit(graph, *training(runs, seed), indices):
            heads[name] = head
            audit.append(dict(seed=seed, positive=name, **stats))
        both = quality_study.head(runs, seed, "both")
        if not np.array_equal(both.offset, heads["extra"].offset) or not np.allclose(
            both.matrix, heads["extra"].matrix, rtol=0, atol=1e-7
        ):
            raise ValueError("Extra arm did not reproduce the saved adapter")
        for panel in quality_study.RNG:
            scores.extend(evaluate(runs, seed, panel, heads))
            print(seed, panel, flush=True)
    out.mkdir(parents=True)
    metric_study._save(out / "fit.csv", audit)
    metric_study._save(out / "scores.csv", scores)
    metric_study._save(out / "effects.csv", list(effects(scores)))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("runs", "out"):
        parser.add_argument("--" + key, type=Path, required=True)
    run(**vars(parser.parse_args()))
