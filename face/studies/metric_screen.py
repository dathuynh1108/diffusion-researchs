"""Replay key exploratory contrasts using only the two original validation sets."""

import argparse
from pathlib import Path

import numpy as np

from ..reviews.teacher_study.analysis.compact_head import CompactHead
from . import image_verify, metric_head
from .metric_study import _save


def heads(train, photo):
    x, y = train.astype(np.float64), photo.astype(np.float64)
    if x.shape != (1400, 32, 512) or y.shape != (1400, 8, 512):
        raise ValueError("Expected matched training and unused views")
    if not np.allclose(np.linalg.norm(y, axis=2), 1, atol=1e-6, rtol=0):
        raise ValueError("Unused views must be unit vectors")
    compressed = metric_head.fit([x])
    center = x.mean((0, 1))
    basis = np.eye(len(center))
    yield "center", CompactHead(basis, center)
    b = x.reshape(len(x), 8, 4, -1).mean(1)
    rng = np.random.default_rng(881)
    perm = rng.permuted(np.broadcast_to(np.arange(32), x.shape[:2]), axis=1)
    fake = x[np.arange(len(x))[:, None], perm].reshape(len(x), 8, 4, -1).mean(1)
    scatters = {
        "within": metric_head._within(x),
        "blocks": metric_head._within(b),
        "random_blocks": metric_head._within(fake),
        "eight_seen": metric_head._within(x[:, :8]),
        "eight_unused": metric_head._within(y),
        "pooled": metric_head._within(np.concatenate([x, y], 1)),
    }
    p = next(v for k, v in metric_head.teacher.walk_blocks(x) if k == "one")
    for step in (1, 2, 4):
        scatters[f"step{step}"] = metric_head._within(p @ x)
        p = p @ p
    for key, s in scatters.items():
        yield key, metric_head._head(basis, metric_head._unit_trace(s), center)
    for name in ("pca", "wccn", "full", "graph"):
        yield name, compressed[name]


def run(original, frozen, work, out):
    rows = []
    for seed in (42, 43):
        folder = f"seed-{seed}"
        train = np.load(original / "fit" / (folder + ".npy"), allow_pickle=False)
        with np.load(work / "photo" / (folder + ".npz"), allow_pickle=False) as data:
            models = dict(heads(train, data["photo"]))
        for panel in ("main", "five"):
            with np.load(
                frozen / panel / folder / "A0.npz", allow_pickle=False
            ) as data:
                val = data["val"]
            for name, model in {"raw": None, **models}.items():
                x = val if model is None else model.encode(val)
                # Only ROC ranks are used. A dummy threshold avoids fitting on this panel.
                scores = image_verify._measure(
                    image_verify._panel(x, x.shape[1]),
                    np.ones((1, len(x)), dtype=np.int64),
                    np.ones((1, 2)),
                )
                rows.append(
                    {
                        "panel": panel,
                        "seed": seed,
                        "method": name,
                        "width": x.shape[2],
                        **{
                            key: float(scores[key][0])
                            for key in ("log_tar", "roc_1000", "roc_10000")
                        },
                    }
                )
            print(seed, panel, flush=True)
    _save(out, rows)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("original", "frozen", "work", "out"):
        parser.add_argument("--" + key, type=Path, required=True)
    run(**vars(parser.parse_args()))
