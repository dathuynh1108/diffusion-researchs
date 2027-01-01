"""Audit an image study offline and export its seed-42 CPU encoders."""

import argparse
import csv
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import torch

from .. import artifacts
from . import image_extract, image_panel, image_train

_SPLITS = ("val", "test")
_RUNTIME = ("format", "fingerprints", "gpu", "torch", "cuda", "precision")


def _record(directory: Path, epochs: int) -> dict:
    state = artifacts.load_snapshot(directory / "final.pt")
    record = {k: state[k] for k in (*_RUNTIME, "config", "prefix", "history")}
    saved = json.loads((directory / "history.json").read_text(encoding="utf-8"))
    if record != saved or state["epoch"] != epochs or len(record["history"]) != epochs:
        raise ValueError("Saved history disagrees with its final checkpoint")
    return record


def _check_fork(folder: Path) -> None:
    """Tie every arm to the actual two-epoch checkpoint, including wall times."""
    prefix = _record(folder / "prefix", 2)
    digest = image_train.sha(folder / "prefix" / "final.pt")
    if prefix["prefix"] is not None:
        raise ValueError("Unexpected parent of the shared warmup")
    for arm in image_train.ARMS:
        record = _record(folder / arm, 77)
        if record["prefix"] != digest:
            raise ValueError("Shared checkpoint digest mismatch")
        if (
            record["history"][:2] != prefix["history"]
            or any(record[k] != prefix[k] for k in _RUNTIME)
            or (arm == "A0" and record["config"] != prefix["config"])
        ):
            raise ValueError("Training histories do not share the recorded warmup")


def _inputs(panel: Path, layout) -> torch.Tensor:
    splits = layout.load_panel(panel)
    return torch.stack(
        [
            splits[name][owner * layout.VIEWS + view][0]
            for name in _SPLITS
            for owner in range(2)
            for view in range(2)
        ]
    )


def _checked(z: np.ndarray, shape: tuple[int, ...]) -> np.ndarray:
    if (
        z.shape != shape
        or z.dtype != np.float32
        or not np.allclose(np.linalg.norm(z, axis=-1), 1, rtol=0, atol=1e-6)
    ):
        raise ValueError("Expected finite unit FP32 verification embeddings")
    return z


def _saved(path: Path, layout) -> np.ndarray:
    shape = (layout.PER_SPLIT, layout.VIEWS, 512)
    with np.load(path, allow_pickle=False) as data:
        if sorted(data.files) != ["test", "val"]:
            raise ValueError("Expected only validation and test embeddings")
        return np.stack([_checked(data[k], shape)[:2, :2] for k in _SPLITS]).reshape(
            2, 4, 512
        )


@torch.inference_mode()
def _infer(model, images: torch.Tensor) -> np.ndarray:
    result = model.eval()(images).numpy()
    return _checked(result, (8, 512)).reshape(2, 4, 512)


def _cosines(z):
    unit = z / np.linalg.norm(z, axis=-1, keepdims=True)
    i, j = np.triu_indices(4, k=1)
    return (unit @ unit.swapaxes(1, 2))[:, i, j]


def _compare(actual, expected, *, scripted=False):
    """Compare eight vectors and six unordered pairs within each split."""
    a, b = actual.astype(np.float64), expected.astype(np.float64)
    delta = a - b
    errors = {
        "max_abs": float(np.abs(delta).max()),
        "max_l2": float(np.linalg.norm(delta, axis=-1).max()),
        "max_cosine_abs": float(np.abs(_cosines(a) - _cosines(b)).max()),
    }
    # The GPU reference can use different convolution kernels. A 0.01 L2
    # deviation between unit vectors requires agreement of at least 0.99995.
    limits = (1e-6, 1e-5, 1e-6) if scripted else (2e-3, 1e-2, 2e-3)
    if any(err > bound for err, bound in zip(errors.values(), limits, strict=True)):
        raise ValueError("Encoder replay exceeds the numerical tolerance")
    return errors


def _audit(folder, seed, images, embeddings, stage, primary, layout):
    replay = {}
    if primary is None:
        models = image_extract._models(folder, seed)
        _check_fork(folder)
    else:
        from . import image_late

        models = image_late.verify(primary / folder.name, folder, seed)
        errors = json.loads((folder / "replay.json").read_text(encoding="utf-8"))
        if not errors or any(not np.isfinite(e) or e < 0 for e in errors.values()):
            raise ValueError("Invalid epoch 31 replay differences")
        replay = {"epoch31_max_error": max(errors.values())}
    for arm, model in models.items():
        cpu = _infer(model, images)
        saved = _saved(embeddings / f"{arm}.npz", layout)
        errors = _compare(cpu, saved)
        script = {}
        if seed == 42:
            path = stage / "seed-42" / f"{arm}.pt"
            artifacts.export(folder / arm / "final.pt", path)
            loaded = torch.jit.load(str(path), map_location="cpu")
            script = _compare(_infer(loaded, images), cpu, scripted=True)
        yield {
            "seed": seed,
            "arm": arm,
            "images": 8,
            "pairs": 12,
            **replay,
            **errors,
            **{f"script_{key}": script.get(key) for key in errors},
        }


def run(
    root: Path,
    panel: Path,
    embeddings: Path,
    out: Path,
    primary: Path | None = None,
    five=False,
) -> None:
    """Publish scripts and aggregate errors together only after all checks pass."""
    if out.exists():
        raise FileExistsError("Export destination already exists")
    if five:
        from . import image_five_panel as layout
    else:
        layout = image_panel
    images = _inputs(panel, layout)
    out.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=out.parent, prefix=".export-") as tmp:
        stage = Path(tmp)
        rows = []
        for seed in image_train.SEEDS:
            name = f"seed-{seed}"
            rows.extend(
                _audit(
                    root / name, seed, images, embeddings / name, stage, primary, layout
                )
            )
        with (stage / "audit.csv").open("x", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator="\n")
            writer.writeheader()
            writer.writerows(rows)
        stage.rename(out)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("root", "panel", "embeddings", "out"):
        parser.add_argument("--" + name, type=Path, required=True)
    parser.add_argument(
        "--primary", type=Path, help="Original results for auditing late switches only"
    )
    parser.add_argument("--five", action="store_true")
    args = parser.parse_args()
    try:
        run(**vars(args))
    except (OSError, ValueError, KeyError, RuntimeError, EOFError) as error:
        parser.exit(1, f"Offline replay failed ({type(error).__name__}).\n")


if __name__ == "__main__":
    main()
