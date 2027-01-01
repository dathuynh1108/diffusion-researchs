"""Export replay-checked single and aligned Graph512 models and time CPU forward."""

import argparse
import csv
import json
import platform
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter_ns

import numpy as np
import torch
from torch import nn

from ..artifacts import write_json
from . import (
    image_export,
    image_fit_data,
    image_train,
    metric_export,
    quality_alignment,
    quality_export,
    quality_study,
)
from . import image_five_panel as five

SINGLE = "arcface-graph512.pt"
FUSION = "arcface-graph512-fusion.pt"
SEEDS = (42, 43, 44, 45)


class Fusion(nn.Module):
    """Aligned RGB FP32 NCHW in [-1,1]. Each row uses the four encoders alone."""

    def __init__(self, models, rotations):
        super().__init__()
        self.models = nn.ModuleList(models)
        self.register_buffer("rotations", torch.tensor(rotations, dtype=torch.float32))

    def _mean(self, rgb: torch.Tensor):
        z = torch.stack([model(rgb) for model in self.models])
        if not torch.all(torch.abs(z.square().sum(2) - 1) < 1e-5):
            raise ValueError("Expected finite unit Graph512 vectors")
        c = torch.bmm(z, self.rotations).mean(0)
        r2 = c.square().sum(1, keepdim=True)
        if not torch.all(torch.isfinite(r2) & (r2 >= 1e-24)):
            raise ValueError("Expected a finite nonzero mean direction")
        return c, r2

    def forward(self, rgb: torch.Tensor) -> torch.Tensor:
        """Unit descriptor. Its cosine with another image is C/R."""
        c, r2 = self._mean(rgb)
        return c / torch.sqrt(r2)

    @torch.jit.export
    def c_over_r2(self, rgb: torch.Tensor) -> torch.Tensor:
        """Use raw inner products for C/R². Do not normalize or clip."""
        c, r2 = self._mean(rgb)
        return c / r2


def _maps(runs, heads):
    """Verify the frozen rotation file against the corresponding training rows."""
    work = runs / "quality"
    path = work / "maps/graph.npy"
    rotations = np.load(path, allow_pickle=False)
    with (work / "models/fit.csv").open() as f:
        training = {int(row["seed"]): row["train"] for row in csv.DictReader(f)}
    panels = []
    for seed in SEEDS:
        source = runs / "graph_full/fit" / f"seed-{seed}.npy"
        if image_train.sha(source) != training[seed]:
            raise ValueError("Training fingerprint mismatch")
        x = np.load(source, allow_pickle=False)
        panels.append(
            quality_alignment._checked(x, quality_alignment._TRAIN, heads[seed])
        )
    expected = quality_alignment.fit(panels)
    if (
        rotations.shape != expected.shape
        or rotations.dtype.kind != "f"
        or not np.allclose(rotations, expected, atol=1e-6, rtol=0)
    ):
        raise ValueError("Unexpected training alignment or seed order")
    return rotations, image_train.sha(path)


def _inputs(runs, heads):
    work = runs / "quality"
    with (work / "fresh/audit.csv").open() as f:
        records = {int(row["seed"]): row for row in csv.DictReader(f)}
    owners = np.linspace(0, five.PER_SPLIT - 1, 8, dtype=int)
    models, cpu, cached, hashes = [], [], [], []
    for seed in SEEDS:
        folder = f"seed-{seed}"
        base = runs / "graph_full/results" / folder
        backbone = image_fit_data._encoder(base, seed, "A0").eval()
        digest = image_train.sha(base / "A0/final.pt")
        if seed == SEEDS[0]:
            x, saved = quality_export._sample(work, digest)
        else:
            path = work / "fresh" / f"{folder}.npz"
            row = records[seed]
            if row["checkpoint"] != digest or row["vectors"] != image_train.sha(path):
                raise ValueError("Unexpected validation vectors or checkpoint")
            with np.load(path, allow_pickle=False) as cache:
                shape = (five.PER_SPLIT, five.VIEWS, 512)
                panel = image_export._checked(cache["val"], shape)
                saved = panel[owners][:, [0, -1]].reshape(-1, 512)
        head = heads[seed]
        cpu.append(head.encode(backbone(x).numpy()))
        cached.append(head.encode(saved))
        quality_export._compare(cpu[-1], cached[-1], 1e-3)
        models.append(metric_export.Verifier(backbone, head).eval())
        hashes.append(
            {
                "seed": seed,
                "encoder_sha256": digest,
                "head_sha256": image_train.sha(work / "models" / folder / "graph.npz"),
            }
        )
    return models, x, cpu, cached, hashes


def _reference(xs, rotations):
    panels = [x[None] for x in xs]
    unit = quality_alignment.transform(panels, rotations)[0]
    aligned = [
        quality_alignment._unit(x) @ r for x, r in zip(xs, rotations, strict=True)
    ]
    radius = np.linalg.norm(np.mean(aligned, axis=0), axis=1, keepdims=True)
    return unit, unit / radius


def _dot_errors(actual, expected, tolerance):
    a, b = actual.astype(float), expected.astype(float)
    i, j = np.triu_indices(len(a), 1)
    errors = {
        "max_l2": float(np.linalg.norm(a - b, axis=1).max()),
        "max_dot_error": float(np.abs((a @ a.T - b @ b.T)[i, j]).max()),
    }
    if not np.isfinite(list(errors.values())).all() or max(errors.values()) > tolerance:
        raise ValueError("Export disagrees with the unnormalized reference")
    return errors


def _check(forward, x, cpu, cached, *, unit=True):
    batch = forward(x).numpy()
    one = torch.cat([forward(row[None]) for row in x]).numpy()
    for z in (batch, one):
        if z.shape != (len(x), 512) or z.dtype != np.float32:
            raise ValueError("Expected 512 FP32 columns")
        if unit:
            image_export._checked(z, (len(x), 512))
    compare = quality_export._compare if unit else _dot_errors
    return {
        "vs_cpu_numpy": compare(batch, cpu, 1e-5),
        "vs_cached_numpy": compare(batch, cached, 1e-3),
        "single_vs_batch": compare(one, batch, 1e-5 if unit else 1e-4),
    }


def _benchmark(single, fusion, x, warmup=4, trials=20):
    """Alternate AB/BA. Each timed call includes only forward of a loaded module."""
    results = {
        "torch": str(torch.__version__),
        "machine": platform.machine(),
        "threads": torch.get_num_threads(),
        "warmup_pairs": warmup,
        "timed_pairs": trials,
        "order": "alternating AB/BA",
    }
    models = (single, fusion)
    for size in (1, 16):
        batch = x[:size]
        elapsed = np.empty((2, trials))
        for t in range(-warmup, trials):
            for k in (0, 1) if t % 2 == 0 else (1, 0):
                model = models[k]
                start = perf_counter_ns()
                model(batch)
                stop = perf_counter_ns()
                if t >= 0:
                    elapsed[k, t] = (stop - start) / 1e6
        results[f"batch_{size}"] = {
            name: dict(
                zip(
                    ("p25", "median", "p75"),
                    np.percentile(values, [25, 50, 75]).tolist(),
                    strict=True,
                )
            )
            for name, values in (
                ("single_ms", elapsed[0]),
                ("fusion_ms", elapsed[1]),
                ("paired_ratio", elapsed[1] / elapsed[0]),
            )
        }
    return results


def _save(model, path):
    torch.jit.save(torch.jit.script(model.eval()), str(path))
    loaded = torch.jit.load(str(path), map_location="cpu").eval()
    return loaded, {
        "model_bytes": path.stat().st_size,
        "model_sha256": image_train.sha(path),
    }


@torch.inference_mode()
def run(runs: Path, out: Path):
    if out.exists():
        raise FileExistsError(out)
    heads = {seed: quality_study.head(runs, seed, "graph") for seed in SEEDS}
    if any(
        h.matrix.shape != (512, 512) or np.linalg.matrix_rank(h.matrix) != 512
        for h in heads.values()
    ):
        raise ValueError("Expected full-rank 512-D Graph heads")
    rotations, digest = _maps(runs, heads)
    models, x, cpu, cached, hashes = _inputs(runs, heads)
    cpu_unit, cpu_dot = _reference(cpu, rotations)
    saved_unit, saved_dot = _reference(cached, rotations)
    out.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=out.parent, prefix=".fusion-export-") as tmp:
        stage = Path(tmp)
        single, sizes = _save(models[0], stage / SINGLE)
        fusion, fusion_sizes = _save(Fusion(models, rotations), stage / FUSION)
        audit = {
            "device": "cpu",
            "encoder": "A0",
            "head": "graph",
            "split": "fresh/val",
            "images": len(x),
            "pairs": len(x) * (len(x) - 1) // 2,
            "dimension": 512,
            "rotations_sha256": digest,
            "components": hashes,
            "single": {
                "seed": SEEDS[0],
                **sizes,
                **_check(single, x, cpu[0], cached[0]),
            },
            "fusion": {
                **fusion_sizes,
                "forward": _check(fusion, x, cpu_unit, saved_unit),
                "c_over_r2": _check(
                    fusion.c_over_r2, x, cpu_dot, saved_dot, unit=False
                ),
            },
            "forward_latency": _benchmark(single, fusion, x),
        }
        write_json(stage / "audit.json", audit)
        stage.rename(out)
    return audit


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("runs", "out"):
        parser.add_argument("--" + key, type=Path, required=True)
    torch.set_num_threads(2)
    print(json.dumps(run(**vars(parser.parse_args())), indent=2))
