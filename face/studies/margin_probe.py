"""Training-only check of class graph predictions on eight disjoint photos.

Predict each photo's highest-scoring *wrong* Graph512 prototype. Both folds
share the 32-view prototype graph. Only the opposite query classes supply
eight-photo outcomes to the conditional softmax. No adapter is updated.
"""

import argparse
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch

from . import image_train, image_verify, margin_digi, margin_geometry, metric_study
from .quality_alignment import _unit

METRICS = ("top1", "top5", "mrr")


def _inputs(runs, seed):
    _, centers, photos = margin_digi._inputs(runs, seed)
    return centers, image_verify._panel(photos.numpy(), 8)


def _graph(centers):
    direct, p, degree = margin_geometry.geometry(centers)
    degree = np.broadcast_to(np.log(degree), p.shape)
    norm = _unit(p)
    return {
        "direct": direct,
        "two_hop": p @ p,
        "shared": norm @ norm.T,
        "degree": degree,
    }


def _targets(centers, photo):
    scores = photo.reshape(-1, centers.shape[1]) @ centers.T
    scores = scores.reshape(*photo.shape[:2], len(centers))
    ix = np.arange(len(centers))
    scores[ix, :, ix] = -np.inf
    top = scores.argmax(2)
    if np.any((scores == scores.max(2, keepdims=True)).sum(2) != 1):
        raise ValueError("Ambiguous hardest wrong prototype")
    return top


def _fit(features, owners, targets):
    """Conditional logit, a single global coefficient per feature, no class effects."""
    x = torch.as_tensor(features[owners], dtype=torch.float64)
    excluded = torch.from_numpy(owners)[:, None]
    chosen = torch.from_numpy(targets[owners])
    w = torch.zeros(x.shape[-1], dtype=x.dtype, requires_grad=True)
    optimizer = torch.optim.LBFGS(
        [w], max_iter=50, line_search_fn="strong_wolfe", tolerance_change=1e-13
    )

    def closure():
        optimizer.zero_grad()
        logits = (x @ w).scatter(1, excluded, -torch.inf)
        loss = -logits.log_softmax(1).gather(1, chosen).mean()
        loss.backward()
        return loss

    optimizer.step(closure)
    if not torch.isfinite(closure()) or w.grad.abs().max() > 1e-5:
        raise RuntimeError("Conditional softmax did not converge")
    return w.detach().numpy()


def _conditional(graph, targets):
    features = np.stack(
        [
            graph["direct"] / margin_geometry.TEMP,
            graph["degree"],
            np.log(graph["two_hop"]),
        ],
        axis=-1,
    )
    # A common partition across seeds. Each held query retains every candidate.
    folds = np.array_split(np.random.default_rng(9147).permutation(len(targets)), 2)
    for method, width in (("direct_degree", 2), ("direct_degree_two_hop", 3)):
        x = features[:, :, :width]
        scores = np.empty_like(graph["direct"])
        coefs = []
        for f, held in enumerate(folds):
            w = _fit(x, folds[1 - f], targets)
            scores[held] = x[held] @ w
            coefs.append(w)
        yield method, scores, coefs


def _rates(scores, targets):
    """Average all photo ranks per query class before any resampling."""
    values = scores.copy()
    np.fill_diagonal(values, -np.inf)
    order = np.argsort(-values, axis=1, kind="stable")
    ranks = np.empty_like(order)
    ranks[np.arange(len(order))[:, None], order] = np.arange(1, len(order) + 1)
    selected = np.take_along_axis(ranks, targets, axis=1)
    return np.column_stack(
        [(selected == 1).mean(1), (selected <= 5).mean(1), (1 / selected).mean(1)]
    )


def _summary(by_method):
    means = {method: np.mean(values, axis=0) for method, values in by_method.items()}
    scores = [
        {"method": name, **dict(zip(METRICS, x.mean(0), strict=True))}
        for name, x in means.items()
    ]
    n = len(means["direct"])
    weights = (
        np.random.default_rng(9148).multinomial(n, np.full(n, 1 / n), size=2000) / n
    )
    effects = []
    for method, control in (
        ("two_hop", "direct"),
        ("shared", "direct"),
        ("direct_degree_two_hop", "direct_degree"),
        ("direct_degree_two_hop", "direct"),
    ):
        delta = means[method] - means[control]
        lo, hi = np.quantile(weights @ delta, [0.025, 0.975], axis=0)
        wins = (
            np.mean(np.array(by_method[method]) - by_method[control], axis=1) > 0
        ).sum(0)
        for i, key in enumerate(METRICS):
            effects.append(
                {
                    "method": method,
                    "control": control,
                    "metric": key,
                    "delta": delta[:, i].mean(),
                    "lo": lo[i],
                    "hi": hi[i],
                    "positive_seeds": wins[i],
                }
            )
    return scores, effects


def run(runs: Path, out: Path):
    if out.exists():
        raise FileExistsError(out)
    data = defaultdict(list)
    points, fit = [], []
    for seed in image_train.SEEDS:
        centers, photo = _inputs(runs, seed)
        targets = _targets(centers, photo)
        graph = _graph(centers)
        for method, scores, coeffs in _conditional(graph, targets):
            graph[method] = scores
            for fold, w in enumerate(coeffs):
                fit.append(
                    {
                        "seed": seed,
                        "method": method,
                        "held_fold": fold,
                        "scaled_cosine": w[0],
                        "log_degree": w[1],
                        "log_two_hop": w[2] if len(w) == 3 else "",
                    }
                )
        for name, scores in graph.items():
            values = _rates(scores, targets)
            data[name].append(values)
            points.append(
                {
                    "seed": seed,
                    "method": name,
                    "classes": len(centers),
                    "photos": targets.size,
                    **dict(zip(METRICS, values.mean(0), strict=True)),
                }
            )
        print(seed, flush=True)
    summary, effects = _summary(data)
    out.mkdir(parents=True)
    for key, rows in (
        ("points", points),
        ("fit", fit),
        ("summary", summary),
        ("effects", effects),
    ):
        metric_study._save(out / f"{key}.csv", rows)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--runs", type=Path, default=Path("runs"))
    parser.add_argument("--out", type=Path, required=True)
    torch.set_num_threads(1)
    run(**vars(parser.parse_args()))
