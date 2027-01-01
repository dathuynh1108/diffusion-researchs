"""Seed-42 validation pilot: one ascent step through the last A0 residual block."""

import argparse
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import torch
from torch.nn.functional import normalize

from ..models import IRBlock
from ..reviews.teacher_study.analysis.compact_head import CompactHead
from . import (
    image_export,
    image_fit_data,
    image_verify,
    metric_encode,
    metric_study,
    quality_features,
    quality_loss,
)
from .image_batches import _normalize

SEED = 42
BATCH = 64
PROBE = 256
TARGET = 0.03


def _unit(x):
    return x / np.linalg.norm(x, axis=-1, keepdims=True)


def _direction(raw, center, matrix):
    """Differentiate the fixed FP64 Graph projection before the FP32 CNN replay."""
    projected = (raw.astype(float) - center) @ matrix
    z = _unit(projected)
    pos, neg = quality_loss.mine(z)
    g = quality_loss.derivative(z, pos) - quality_loss.derivative(z, neg)
    flat = z.reshape(g.shape)
    head = np.eye(g.shape[1]) + quality_loss.update(flat.T @ g, 0.1)
    norm = np.linalg.norm(projected.reshape(g.shape), axis=1, keepdims=True)
    dq = ((g - flat * (flat * g).sum(1, keepdims=True)) / norm) @ matrix.T
    stats = {
        "positive_pairs": len(pos.value),
        "negative_pairs": len(neg.value),
        "objective": pos.value.mean() - neg.value.mean(),
    }
    return dq, flat, head, stats


def _accumulate(prefix, tail, images, raw, dq, device):
    """Sum the globally weighted derivatives without averaging again per batch."""
    grad = torch.from_numpy(dq.astype(np.float32))
    replay = []
    for i in range(0, len(images), BATCH):
        with torch.no_grad():
            rgb = torch.from_numpy(images[i : i + BATCH]).to(device)
            # Backward through the residual block needs contiguous NCHW on MPS.
            mid = prefix(_normalize(rgb)).contiguous()
        q = normalize(tail(mid), dim=1)
        replay.append(q.detach().cpu().numpy())
        q.backward(grad[i : i + BATCH].clone().contiguous().to(device))
    error = np.linalg.norm(np.concatenate(replay) - raw.reshape(dq.shape), axis=1).max()
    if not error < 1e-3 or any(p.grad is not None for p in prefix.parameters()):
        raise ValueError("A0 replay failed or frozen prefix received gradients")
    return error


@torch.no_grad()
def _probe(prefix, tail, images, flat, head, project, params, old, device):
    take = np.linspace(0, len(images) - 1, PROBE, dtype=int)
    mids = torch.cat(
        [
            prefix(_normalize(torch.from_numpy(batch).to(device)))
            for batch in np.split(images[take], PROBE // BATCH)
        ]
    )

    def trial(rate):
        # Each probe starts from the same parameters. Only the final step persists.
        for name, p in params.items():
            p.copy_(old[name]).add_(p.grad, alpha=float(rate))
        q = torch.cat(
            [normalize(tail(b.contiguous().clone()), dim=1) for b in mids.split(BATCH)]
        )
        return project(q.cpu().numpy())

    start = trial(0)
    if not np.linalg.norm(start - flat[take], axis=1).max() < 1e-3:
        raise ValueError("Graph replay failed")

    def rms(y):
        return float(np.sqrt(np.mean(np.sum((y - start) ** 2, axis=1))))

    rate = 0.001
    for i in range(6):
        shift = rms(trial(rate))
        if not np.isfinite(shift) or shift <= 0:
            raise ValueError("Invalid feature displacement")
        if abs(shift - TARGET) < 1e-4 or i == 5:
            break
        rate *= TARGET / shift
    if abs(shift - TARGET) >= 1e-3:
        raise ValueError("Could not match the requested training displacement")
    return {
        "probes": i + 1,
        "learning_rate": rate,
        "spatial_rms": shift,
        "head_rms": rms(_unit(start @ head)),
    }


def _scores(z):
    """Log-uniform average TAR over FMR 1e-4 to 1e-3 on validation only."""
    n, v, _ = z.shape
    total = n * (n - 1) * v**2 // 2
    pos, tail, _, _ = image_verify._tail(z, total // 1000 + 10)
    ranks = np.searchsorted(-tail, -pos, side="right")
    area = -np.log10(np.clip(1000 * ranks / total, 0.1, 1))
    cutoff = tail[total // 1000]
    return {
        "log_tar_pct": 100 * area.mean(),
        "tar_1e3_pct": 100 * (pos > cutoff).mean(),
        "mean_genuine": pos.mean(),
        "cutoff_1e3": cutoff,
    }


def _flags(model):
    return [m.training for m in model.modules()], [
        p.requires_grad for p in model.parameters()
    ]


def _pilot(model, photo, raw, validation, reference, graph, device):
    matrix, center = graph.matrix.astype(float), graph.offset.astype(float)

    def project(x):
        return _unit((x.astype(float) - center) @ matrix)

    prefix, tail = model.encoder[:10], model.encoder[10:]
    flags = _flags(model)
    if any(flags[0]):
        raise ValueError("The entire encoder must remain in evaluation mode")
    old = {k: t.detach().clone() for k, t in model.state_dict().items()}
    trainable = {p for p in tail.parameters() if p.requires_grad}
    params = {k: p for k, p in model.named_parameters() if p in trainable}
    dq, flat, head, audit = _direction(raw, center, matrix)
    images = photo.reshape(-1, 112, 112, 3)
    model.zero_grad(set_to_none=True)
    audit["replay_max_l2"] = _accumulate(
        prefix, tail, images, raw.astype(float), dq, device
    )
    audit.update(_probe(prefix, tail, images, flat, head, project, params, old, device))
    model.zero_grad(set_to_none=True)
    with torch.inference_mode():
        tuned = metric_encode._encode(model, validation, device)
    changed = {k for k, t in model.state_dict().items() if not torch.equal(t, old[k])}
    if changed != params.keys() or _flags(model) != flags:
        raise ValueError("Unexpected parameter, mode or batch-normalization change")
    audit["changed_tensors"] = len(changed)
    base = project(reference)
    methods = {"graph": base, "head": _unit(base @ head), "spatial": project(tuned)}
    rows = [
        dict(seed=SEED, stream="balanced_val", method=k, **_scores(x))
        for k, x in methods.items()
    ]
    return rows, audit


def _load(runs, stream, shape):
    path, key = quality_features._reference(runs, stream, SEED)
    with np.load(path, allow_pickle=False) as source:
        return image_export._checked(source[key], shape)


def run(data, runs, out, device):
    if out.exists():
        raise FileExistsError(out)
    folder = runs / "graph_full/results" / f"seed-{SEED}"
    model = image_fit_data._encoder(folder, SEED, "A0").to(device).eval()
    graph = CompactHead.load(runs / "multiview/score-a0" / f"{SEED}-full.npz")
    if graph.matrix.shape != (512, 512) or not isinstance(model.encoder[10], IRBlock):
        raise ValueError("Expected the 512-D Graph head and final A0 residual block")
    raw = _load(runs, "photo", (1400, 8, 512))
    ref = _load(runs, "balanced_val", (1000, 8, 512))
    photo = quality_features._inputs(data, "photo")
    val = quality_features._inputs(data, "balanced_val")
    rows, audit = _pilot(model, photo, raw, val, ref, graph, device)
    record = dict(
        seed=SEED, device=str(device), batch=BATCH, probe_images=PROBE, **audit
    )
    out.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=out.parent) as tmp:
        metric_study._save(Path(tmp) / "metrics.csv", rows)
        metric_study._save(Path(tmp) / "audit.csv", [record])
        Path(tmp).rename(out)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("data", "runs", "out"):
        parser.add_argument("--" + name, type=Path, required=True)
    parser.add_argument("--device", type=torch.device, default="mps")
    torch.set_num_threads(2)
    run(**vars(parser.parse_args()))
