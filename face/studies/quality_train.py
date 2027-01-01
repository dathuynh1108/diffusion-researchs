"""Fit the predeclared same-width loss and controls using training data only."""

import argparse
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import torch
from torch.nn import functional as F

from ..models import ArcFaceHead
from ..reviews.teacher_study.analysis.compact_head import CompactHead
from . import image_train, image_verify, metric_study
from . import quality_loss as loss

WIDTH = 512
OWNERS = 1400
STEPS = 3
STEP_SIZE = 0.04


def _arc(graph, train, photo):
    centers = image_verify._panel(graph.encode(train), 32).mean(1)
    centers /= np.linalg.norm(centers, axis=1, keepdims=True)
    x = torch.from_numpy(graph.encode(photo)).flatten(0, 1)
    y = torch.arange(OWNERS).repeat_interleave(8)
    classifier = ArcFaceHead(WIDTH, OWNERS, margin=0.5, scale=64).requires_grad_(False)
    classifier.weight.copy_(torch.from_numpy(centers))
    eye = torch.eye(WIDTH)
    w = eye.clone().requires_grad_(True)
    history = []
    for t in range(STEPS + 1):
        loss = F.cross_entropy(classifier(x @ w, y), y)
        if not torch.isfinite(loss):
            raise FloatingPointError("Expected a finite classification loss")
        history.append(float(loss.detach()))
        if t == STEPS:
            break
        (grad,) = torch.autograd.grad(loss, w)
        # The sum of the spectral step lengths bounds ||W-I||_2 by 0.12.
        direction = grad / torch.linalg.matrix_norm(grad, ord=2)
        with torch.no_grad():
            w.sub_(STEP_SIZE * direction)
    delta = float(torch.linalg.matrix_norm(w.detach() - eye, ord=2))
    if not 0 < delta <= STEPS * STEP_SIZE + 1e-5:
        raise RuntimeError("Adapter exceeded the prespecified movement bound")
    return w.detach().numpy() - np.eye(WIDTH), history


def fit(graph, train, photo):
    if (
        train.shape != (1400, 32, 512)
        or photo.shape != (1400, 8, 512)
        or graph.matrix.shape != (512, 512)
    ):
        raise ValueError("Unexpected training layout")
    for x in (train, photo):
        image_verify._panel(x, x.shape[1])
    seen_p, seen_n = loss.components(graph.encode(train[:, :8]))
    z = graph.encode(photo)
    p, n = loss.components(z)
    (uniform,) = loss.components(z, all_positive=True)
    raw = CompactHead(np.eye(512), np.zeros(512))
    direct = loss.adapt(raw, photo)
    gradients = {
        "seen": seen_p - seen_n,
        "new_pos": p - seen_n,
        "new_neg": seen_p - n,
        "both": p - n,
        "uniform": uniform - n,
        "pos": p,
        "neg": -n,
    }
    residuals = {k: loss.update(g) for k, g in gradients.items()}
    residuals["arc"], ce = _arc(graph, train, photo)
    models = {k: loss.merge(graph, e) for k, e in residuals.items()}
    models.update(graph=graph, direct=direct)
    diagnostic = {
        "cos_positive_negative_updates": -(p * n).sum()
        / (np.linalg.norm(p) * np.linalg.norm(n)),
        "ce_start": ce[0],
        "ce_end": ce[-1],
        "step_arc": np.linalg.norm(residuals["arc"], ord=2),
        "step_both": np.linalg.norm(residuals["both"], ord=2),
    }
    return models, diagnostic


def run(runs, out):
    torch.manual_seed(782)
    torch.set_num_threads(2)
    if out.exists():
        raise FileExistsError(out)
    out.parent.mkdir(parents=True, exist_ok=True)
    audit, rows = [], []
    with TemporaryDirectory(dir=out.parent) as temp:
        stage = Path(temp)
        for seed in image_train.SEEDS:
            name = f"seed-{seed}"
            graph_path = runs / "multiview" / "score-a0" / f"{seed}-full.npz"
            train_path = runs / "graph_full" / "fit" / f"{name}.npy"
            aux_path = runs / "metric" / "photo" / f"{name}.npz"
            with np.load(aux_path, allow_pickle=False) as src:
                photos = src["photo"]
            models, stats = fit(
                CompactHead.load(graph_path),
                np.load(train_path, allow_pickle=False),
                photos,
            )
            folder = stage / name
            folder.mkdir()
            for method, head in models.items():
                path = folder / f"{method}.npz"
                head.save(path)
                singular = np.linalg.svd(head.matrix.astype(float), compute_uv=False)
                if singular[-1] <= 1e-6:
                    raise ValueError("Rank deficient fitted head")
                rows.append(
                    {
                        "seed": seed,
                        "method": method,
                        "smallest": singular[-1],
                        "largest": singular[0],
                        "sha256": image_train.sha(path),
                    }
                )
            audit.append(
                dict(
                    seed=seed,
                    graph=image_train.sha(graph_path),
                    train=image_train.sha(train_path),
                    photo=image_train.sha(aux_path),
                    **stats,
                )
            )
            print(seed, stats, flush=True)
        metric_study._save(stage / "fit.csv", audit)
        metric_study._save(stage / "heads.csv", rows)
        stage.rename(out)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--runs", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    run(**vars(parser.parse_args()))
