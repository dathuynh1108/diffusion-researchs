"""Validation-only DigiFace screen of class margins on frozen Graph512 features.

Use 32 views per owner for prototypes and eight distinct views for all updates.
ROC rates are fractions. No test array is loaded or scored.
"""

import argparse
from pathlib import Path
from tempfile import TemporaryDirectory
from time import monotonic

import numpy as np
import torch
from torch.nn import functional as F

from ..reviews.teacher_study.analysis.compact_head import CompactHead
from . import image_train, image_verify, margin_geometry, metric_study, quality_loss
from .channel_conditions import row
from .quality_alignment import _unit
from .quality_train import OWNERS, STEP_SIZE, STEPS, WIDTH

REPORT = Path(__file__).resolve().parents[1] / "reports/digiface"
PANELS = {"balanced": "part4", "part5": "part5"}
RATES = ("log_tar", "roc_1000", "roc_10000")


def _inputs(runs, seed):
    files = {
        "graph": runs / f"multiview/score-a0/{seed}-full.npz",
        "train": runs / f"graph_full/fit/seed-{seed}.npy",
        "photo": runs / f"metric/photo/seed-{seed}.npz",
    }
    audit = row(REPORT / "quality/fit/fit.csv", seed=seed)
    if any(image_train.sha(path) != audit[k] for k, path in files.items()):
        raise ValueError("Training input hash mismatch")
    graph = CompactHead.load(files["graph"])
    train = np.load(files["train"], allow_pickle=False)
    with np.load(files["photo"], allow_pickle=False) as archive:
        photo = archive["photo"]
    if (
        train.shape != (OWNERS, 32, WIDTH)
        or photo.shape != (OWNERS, 8, WIDTH)
        or graph.matrix.shape != (WIDTH, WIDTH)
    ):
        raise ValueError("Expected 32 prototype and 8 training views for Graph512")
    centers = _unit(image_verify._panel(graph.encode(train), 32).mean(1))
    return graph, centers, torch.from_numpy(graph.encode(photo))


def _validation(runs, panel, seed):
    audit = row(REPORT / f"camera/{PANELS[panel]}/audit.csv", seed=seed)
    path = runs / f"multiview/{panel}/seed-{seed}.npz"
    if image_train.sha(path) != audit["vectors"]:
        raise ValueError("Validation input hash mismatch")
    with np.load(path, allow_pickle=False) as archive:
        val = archive["val"]
    if val.shape != (1000, 8, WIDTH) or val.dtype != np.float32:
        raise ValueError("Unexpected validation layout")
    return val


def _replay(runs, seed, head):
    expected = row(REPORT / "quality/fit/heads.csv", seed=seed, method="arc")
    path = runs / f"quality/models/seed-{seed}/arc.npz"
    if image_train.sha(path) != expected["sha256"]:
        raise ValueError("Stored fixed-margin head hash mismatch")
    reference = CompactHead.load(path)
    np.testing.assert_array_equal(head.offset, reference.offset)
    np.testing.assert_allclose(head.matrix, reference.matrix, atol=1e-5, rtol=0)
    return float(np.max(np.abs(head.matrix - reference.matrix)))


def fit(photos, centers, margins, chunk=1024):
    """Accumulate a full-batch gradient before taking each spectral-norm step."""
    owners, views, width = photos.shape
    x = photos.flatten(0, 1)
    labels = torch.arange(owners).repeat_interleave(views)
    weights = F.normalize(torch.from_numpy(centers).float())
    angles = torch.from_numpy(margins)
    eye = torch.eye(width)
    w = eye.clone()
    history = []
    for step in range(STEPS + 1):
        w.requires_grad_(step < STEPS)
        ce = 0.0
        for features, y in zip(x.split(chunk), labels.split(chunk), strict=True):
            cosine = F.linear(F.normalize(features @ w), weights)
            loss = margin_geometry.loss(cosine, y, angles) * (len(y) / len(x))
            ce += float(loss.detach())
            if w.requires_grad:
                loss.backward()
        if not np.isfinite(ce):
            raise FloatingPointError("Nonfinite training CE")
        history.append(ce)
        if step == STEPS:
            break
        grad = w.grad
        if not step:
            first = grad.clone()
        w.grad = None
        with torch.no_grad():
            w.sub_(STEP_SIZE * (grad / torch.linalg.matrix_norm(grad, ord=2)))
    delta = w - eye
    distance = float(torch.linalg.matrix_norm(delta, ord=2))
    if not 0 < distance <= STEPS * STEP_SIZE + 1e-5:
        raise RuntimeError("Adapter exceeded the spectral movement bound")
    return (
        delta,
        first,
        {"step_norm": distance, **{f"ce_{i}": v for i, v in enumerate(history)}},
    )


def _train(runs, seed, folder, controls):
    graph, centers, photos = _inputs(runs, seed)
    if controls:
        tables = {
            "fixed": margin_geometry.tables(centers)["fixed"],
            **margin_geometry.controls(centers),
        }
    else:
        tables = margin_geometry.tables(centers)
    heads = {"raw": None, "graph": graph}
    rows = []
    for method in tables:
        delta, grad, stats = fit(photos, centers, tables[method])
        head = quality_loss.merge(graph, delta.numpy())
        if method == "fixed":
            fixed, base_grad = delta, grad
            stats["replay_max_abs"] = _replay(runs, seed, head)
        stats["grad_cos_fixed"] = float(
            F.cosine_similarity(
                grad.double().flatten(), base_grad.double().flatten(), dim=0
            )
        )
        stats["distance_fixed"] = float(torch.linalg.matrix_norm(delta - fixed))
        heads[method] = head
        path = folder / f"{method}.npz"
        head.save(path)
        stats["sha256"] = image_train.sha(path)
        rows.append(dict(seed=seed, method=method, **stats))
        print(seed, method, stats, flush=True)
    return heads, rows


def _rates(z):
    # Rank statistics only. Dummy cutoffs skip fitting any deployment threshold.
    weights = np.ones((1, len(z)), dtype=np.int64)
    values = image_verify._measure(
        image_verify._panel(z, z.shape[1]), weights, np.ones((1, 2))
    )
    return {k: float(values[k][0]) for k in RATES}


def _evaluate(val, heads, panel, seed):
    rates = {
        method: _rates(val if head is None else head.encode(val))
        for method, head in heads.items()
    }
    for method, scores in rates.items():
        yield dict(
            seed=seed,
            panel=panel,
            method=method,
            **scores,
            delta_fixed=scores["log_tar"] - rates["fixed"]["log_tar"],
        )


def _means(rows):
    for panel in PANELS:
        methods = dict.fromkeys(r["method"] for r in rows if r["panel"] == panel)
        for name in methods:
            group = [r for r in rows if r["panel"] == panel and r["method"] == name]
            yield {
                "seed": "mean",
                "panel": panel,
                "method": name,
                **{k: np.mean([r[k] for r in group]) for k in (*RATES, "delta_fixed")},
            }


def run(runs, out, controls=False):
    torch.set_num_threads(2)
    if out.exists():
        raise FileExistsError(out)
    out.parent.mkdir(parents=True, exist_ok=True)
    start = monotonic()
    training, scores = [], []
    with TemporaryDirectory(dir=out.parent) as temp:
        stage = Path(temp)
        for seed in image_train.SEEDS:
            folder = stage / f"seed-{seed}"
            folder.mkdir()
            heads, rows = _train(runs, seed, folder, controls)
            training.extend(rows)
            for panel in PANELS:
                val = _validation(runs, panel, seed)
                scores.extend(_evaluate(val, heads, panel, seed))
                print(seed, panel, round(monotonic() - start, 1), "seconds", flush=True)
        metric_study._save(stage / "train.csv", training)
        metric_study._save(stage / "validation.csv", [*scores, *_means(scores)])
        stage.rename(out)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--runs", type=Path, default=Path("runs"))
    parser.add_argument("--out", type=Path, default=Path("runs/quality/margin-digi"))
    parser.add_argument("--controls", action="store_true")
    run(**vars(parser.parse_args()))
