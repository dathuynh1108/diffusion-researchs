"""Compare seen photos, new photos of the same identities and new identities."""

import argparse
import csv
from pathlib import Path

import numpy as np
import torch

from ..losses import auxiliary
from . import image_bound, image_fit_data, image_novelty_data, image_report
from .image_batches import _normalize

GROUPS = ("seen", "photo", "identity")
BATCHES = 18


@torch.inference_mode()
def encode(model, pixels, device):
    """Feed each 16 × 8 batch in the same order for every arm and split."""
    shape = (BATCHES * image_bound.OWNERS, image_bound.VIEWS, 112, 112, 3)
    if pixels.shape != shape or pixels.dtype != np.uint8:
        raise ValueError("Expected a full uint8 RGB cohort")
    vectors = []
    for chunk in np.split(pixels, BATCHES):
        rgb = torch.from_numpy(chunk.reshape(-1, 112, 112, 3)).to(device)
        vectors.append(model(_normalize(rgb)).cpu().numpy())
    z = np.stack(vectors)
    if z.shape != (BATCHES, 128, 512) or not np.allclose(
        np.linalg.norm(z, axis=-1), 1, rtol=0, atol=1e-6
    ):
        raise ValueError("Encoder must return unit 512-D vectors")
    return z.reshape(BATCHES, image_bound.OWNERS, image_bound.VIEWS, 512)


def probe(batch):
    """Use the production losses on unit embeddings and independent FP64 KL."""
    n, k, d = batch.shape
    data = image_bound.bounds(batch)
    z = torch.as_tensor(batch, dtype=torch.float64).reshape(n * k, d).requires_grad_()
    labels = torch.arange(n).repeat_interleave(k)
    steps = list(image_bound.DEPTHS)
    full = auxiliary(
        z, labels, {"steps": steps, "mode": "align", "conditional_multiplier": 10.0}
    )[0]
    mass = auxiliary(z, labels, {"steps": steps, "mode": "mass"})[0]
    g = torch.autograd.grad(full, z)[0].flatten()
    h = torch.autograd.grad(mass, z)[0].flatten()
    cond10 = 10 * np.mean(
        [part["conditional_kl"].mean().item() for part in data.values()]
    )
    if not np.isclose((full - mass).item(), cond10, rtol=1e-7, atol=1e-12):
        raise ArithmeticError("Training loss disagrees with the FP64 decomposition")
    kl4 = data[4]["conditional_kl"].numpy().ravel()
    result = {
        "p": data[1]["p"].mean().item(),
        "m4": data[4]["m"].mean().item(),
        "kl4": kl4.mean(),
        "cond10": cond10,
        "full": full.item(),
        "grad_relative": ((g - h).norm() / g.norm()).item(),
        "grad_cosine": torch.cosine_similarity(g, h, dim=0).item(),
    }
    if not np.isfinite(list(result.values())).all() or result["full"] <= 0:
        raise ArithmeticError("Invalid diagnostic")
    return result, kl4


def summarize(z):
    rows, losses = zip(*(probe(batch) for batch in z), strict=True)
    metrics = {key: np.mean([r[key] for r in rows]) for key in rows[0]}
    metrics.update(image_bound._concentration(losses))
    metrics["conditional_fraction"] = metrics["cond10"] / metrics["full"]
    return metrics, np.array([r["kl4"] for r in rows])


def run(archive, pilot, root, out, device):
    if out.exists():
        raise FileExistsError(out)
    pixels = image_novelty_data.build(archive, pilot)
    rows = []
    for seed in image_report.SEEDS:
        for arm in image_fit_data.ARMS:
            model = image_fit_data._encoder(root / f"seed-{seed}", seed, arm).to(device)
            previous = None
            for key in GROUPS:
                z = encode(model, pixels[key], device)
                metrics, means = summarize(z)
                greater = None if previous is None else int((means > previous).sum())
                rows.append(
                    dict(
                        seed=seed,
                        arm=arm,
                        group=key,
                        batches=len(z),
                        greater_than_previous=greater,
                        **metrics,
                    )
                )
                previous = means
            print("Computed", seed, arm, flush=True)
            del model
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("x", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("archive", "pilot", "root", "out"):
        parser.add_argument("--" + name, type=Path, required=True)
    parser.add_argument("--device", type=torch.device, default="cpu")
    torch.set_num_threads(2)
    run(**vars(parser.parse_args()))
