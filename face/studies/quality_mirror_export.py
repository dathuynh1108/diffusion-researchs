"""Package and replay the seed-42 A0 mirror descriptor on fresh validation images."""

import argparse
import hashlib
import itertools
import json
import platform
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter_ns

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from ..artifacts import write_json
from . import (
    image_export,
    image_fit_data,
    image_train,
    quality_export,
    quality_limit,
    quality_mirror,
)

MODEL = "arcface-mirror512.pt"


class Mirror(nn.Module):
    """One frozen A0 encoder, aligned FP32 RGB NCHW in [-1,1], unit rows out."""

    def __init__(self, encoder, axis):
        super().__init__()
        if axis.shape != (512,) or not np.isclose(
            np.linalg.norm(axis), 1, rtol=0, atol=1e-6
        ):
            raise ValueError("Expected a unit 512-D mirror axis")
        self.encoder = encoder.eval().requires_grad_(False)
        self.register_buffer("axis", torch.tensor(axis, dtype=torch.float32))

    def _geometry(self, rgb: torch.Tensor):
        if rgb.dtype != torch.float32 or rgb.dim() != 4 or rgb.size(0) == 0:
            raise ValueError("Expected a nonempty FP32 RGB batch")
        z = self.encoder(torch.cat((rgb, rgb.flip(-1)), dim=0))
        if not torch.all(torch.abs(z.square().sum(1) - 1) < 1e-5):
            raise ValueError("Expected finite unit A0 vectors")
        x, reflected = F.normalize(z, dim=1).chunk(2, dim=0)
        c = (x + reflected) / 2
        r = torch.linalg.vector_norm(c, dim=1, keepdim=True).clamp_max(1.0)
        if not torch.all(r >= 1e-8):
            raise ValueError("Antipodal mirror pair")
        return c / r, r

    @torch.jit.export
    def naive(self, rgb: torch.Tensor) -> torch.Tensor:
        """Unit mean of the two directions, for the matched two-view control."""
        d, _ = self._geometry(rgb)
        return d

    def forward(self, rgb: torch.Tensor) -> torch.Tensor:
        d, r = self._geometry(rgb)
        b = 0.5 * r.square()
        return F.normalize(b * d + torch.sqrt(1 - b.square()) * self.axis, dim=1)


class MedianMirror(Mirror):
    """Clamp the radius only for the angular weight. Keep the unit mean intact."""

    def __init__(self, encoder, axis, floor):
        super().__init__(encoder, axis)
        if not 0 < floor <= 1:
            raise ValueError("Expected a median radius in (0, 1]")
        self.floor = float(floor)

    def forward(self, rgb: torch.Tensor) -> torch.Tensor:
        d, r = self._geometry(rgb)
        b = 0.5 * r.clamp_min(self.floor).square()
        return F.normalize(b * d + torch.sqrt(1 - b.square()) * self.axis, dim=1)


def _calibration(runs, panel):
    if panel not in ("mirror", "part5"):
        raise ValueError("Expected mirror or part5 calibration")
    # The verified loader returns both splits. Only calibration rows fit the floor.
    original, flipped = quality_limit.panel_data(runs, 42, panel)[0]
    _, r = quality_mirror.geometry(original, flipped)
    floor = float(np.quantile(r, 0.5))
    # Compute the median independently from cosines, before squaring the radius.
    a, b = original.astype(float), flipped.astype(float)
    cosine = np.sum(a * b, axis=-1) / (
        np.linalg.norm(a, axis=-1) * np.linalg.norm(b, axis=-1)
    )
    median = np.median(np.sqrt(np.clip((1 + cosine) / 2, 0, 1)))
    np.testing.assert_allclose(floor, median, atol=1e-12, rtol=0)
    return {
        "panel": panel,
        "split": "val",
        "images": r.size,
        "quantile": 0.5,
        "floor": floor,
    }


def _cold_reference(runs, x, floor=0.0):
    """Reload A0, run two separate forwards and recompute the axis from scratch."""
    base = runs / "graph_full/results/seed-42"
    model = image_fit_data._encoder(base, 42, "A0").eval()
    original = model(x).numpy()
    reflected = model(torch.from_numpy(np.flip(x.numpy(), axis=-1).copy())).numpy()
    rows = np.load(runs / "graph_full/fit/seed-42.npy", allow_pickle=False)
    rows = rows.reshape(-1, 512).astype(np.float64)
    _, basis = np.linalg.eigh(rows.T @ rows / len(rows))
    u = basis[:, 0]
    if u[np.argmax(np.abs(u))] < 0:
        u = -u

    def unit(z):
        z = z.astype(np.float64, copy=False)
        return z / np.linalg.norm(z, axis=-1, keepdims=True)

    # Independent formula: r² = (1 + cos(x, flip)) / 2.
    a, b = unit(original), unit(reflected)
    weight = (1 + np.sum(a * b, axis=1, keepdims=True)) / 4
    if floor:
        weight = np.maximum(weight, 0.5 * floor**2)
    naive = unit(a + b)
    angular = unit(weight * naive + np.sqrt(1 - weight**2) * u)
    return original, reflected, naive, angular


def _latency(model, x):
    """Balance the six orders of single, naive and angular calls on one image."""
    functions = (model.encoder, model.naive, model)
    orders = tuple(itertools.permutations(range(3)))
    trials = 4 * len(orders)
    ms = np.empty((3, trials))
    batch = x[:1]
    for t in range(-len(orders), trials):
        for i in orders[t % len(orders)]:
            forward = functions[i]
            start = perf_counter_ns()
            forward(batch)
            stop = perf_counter_ns()
            if t >= 0:
                ms[i, t] = (stop - start) / 1e6
    results = {
        "torch": str(torch.__version__),
        "machine": platform.machine(),
        "threads": torch.get_num_threads(),
        "batch": 1,
        "warmup_per_method": len(orders),
        "trials_per_method": trials,
        "order": "all six permutations, repeated four times",
    }
    for key, values in (
        ("single_ms", ms[0]),
        ("naive_ms", ms[1]),
        ("angular_ms", ms[2]),
        ("angular_over_single", ms[2] / ms[0]),
        ("angular_over_naive", ms[2] / ms[1]),
    ):
        results[key] = dict(
            zip(
                ("p25", "median", "p75"),
                np.percentile(values, [25, 50, 75]).tolist(),
                strict=True,
            )
        )
    return results


def _verify(loaded, runs, x, cached, axis, floor=0.0):
    original, flipped, naive, cold = _cold_reference(runs, x, floor)

    def encode(z):
        if not floor:
            return quality_mirror.encode(z[None], flipped[None], axis)[0]
        d, r = quality_mirror.geometry(z[None], flipped[None])
        return quality_mirror.lift(d, 0.5 * np.maximum(r, floor) ** 2, axis)[0]

    expected = encode(original)
    mixed = encode(cached)
    shape = (len(x), 512)

    def checked(y):
        return image_export._checked(y.numpy(), shape)

    batch = checked(loaded(x))
    single = checked(torch.cat([loaded(row[None]) for row in x]))
    compare = quality_export._compare
    return {
        "original_vs_cache": compare(original, cached, 1e-3),
        "naive_vs_cold": compare(checked(loaded.naive(x)), naive, 1e-5),
        "vs_cpu_numpy": compare(batch, expected, 1e-5),
        "vs_cached_original_cpu_flip": compare(batch, mixed, 1e-3),
        "vs_cold_recompute": compare(batch, cold, 1e-5),
        "single_vs_batch": compare(single, batch, 1e-5),
        "horizontal_flip": compare(checked(loaded(x.flip(-1))), batch, 1e-5),
    }


@torch.inference_mode()
def run(runs: Path, out: Path, calibration: str | None = None):
    if out.exists():
        raise FileExistsError(out)
    base = runs / "graph_full/results/seed-42"
    backbone = image_fit_data._encoder(base, 42, "A0").eval()
    digest = image_train.sha(base / "A0/final.pt")
    axis = quality_mirror.axis(runs, 42)
    x, cached = quality_export._sample(runs / "quality", digest)
    record = _calibration(runs, calibration) if calibration is not None else None
    floor = record["floor"] if record else 0.0
    model = MedianMirror(backbone, axis, floor) if record else Mirror(backbone, axis)
    model.eval()
    out.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=out.parent, prefix=".mirror-export-") as temp:
        stage = Path(temp)
        path = stage / MODEL
        torch.jit.save(torch.jit.script(model), str(path))
        loaded = torch.jit.load(str(path), map_location="cpu").eval()
        np.testing.assert_array_equal(loaded.axis.numpy(), axis.astype(np.float32))
        if record and loaded.floor != floor:
            raise ValueError("Serialized calibration floor mismatch")
        audit = {
            "device": "cpu",
            "seed": 42,
            "encoder": "A0",
            "weight": "0.5*max(r,floor)^2" if record else "0.5*r^2",
            **({"calibration": record} if record else {}),
            "split": "fresh/val",
            "images": len(x),
            "pairs": len(x) * (len(x) - 1) // 2,
            "dimension": 512,
            "model_bytes": path.stat().st_size,
            "model_sha256": image_train.sha(path),
            "encoder_sha256": digest,
            "training_sha256": image_train.sha(runs / "graph_full/fit/seed-42.npy"),
            "axis_fp32_sha256": hashlib.sha256(
                loaded.axis.numpy().tobytes()
            ).hexdigest(),
            **_verify(loaded, runs, x, cached, axis, floor),
            "forward_latency": _latency(loaded, x),
        }
        write_json(stage / "audit.json", audit)
        stage.rename(out)
    return audit


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("runs", "out"):
        parser.add_argument("--" + key, type=Path, required=True)
    parser.add_argument("--calibration", choices=("mirror", "part5"))
    torch.set_num_threads(2)
    print(json.dumps(run(**vars(parser.parse_args())), indent=2))
