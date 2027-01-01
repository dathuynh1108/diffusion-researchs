"""Extract the five final encoders' ordered validation and test embeddings."""

import argparse
import json
import re
from pathlib import Path, PureWindowsPath
from tempfile import TemporaryDirectory

import numpy as np
import torch

from ..artifacts import inference_model, load_snapshot
from . import image_panel, image_train
from .image_batches import Resident
from .prepare_eval import PILOT_FINGERPRINTS

_SPLITS = ("val", "test")


def _warmup(state: dict, arm: str) -> list[dict]:
    """Check training metadata independently of the device used for inference."""
    gpu, cuda = state.get("gpu"), state.get("cuda")
    if (
        state.get("precision") != "bf16"
        or not isinstance(gpu, str)
        or not gpu.strip()
        or gpu.strip().casefold().split(":")[0] == "cpu"
        or not isinstance(cuda, str)
        or not cuda.strip()
    ):
        raise ValueError(f"{arm} requires CUDA BF16 training")
    history = state.get("history")
    if (
        type(state.get("epoch")) is not int
        or state["epoch"] != 77
        or not isinstance(history, list)
        or len(history) != 77
    ):
        raise ValueError(f"{arm} requires a complete 77-epoch history")
    for epoch, row in enumerate(history, start=1):
        if (
            not isinstance(row, dict)
            or type(row.get("epoch")) is not int
            or row["epoch"] != epoch
            or type(row.get("updates")) is not int
            or row["updates"] != 150
        ):
            raise ValueError(f"{arm} requires ordered epochs with 150 updates each")
    return history[:2]


def _models(folder: Path, seed: int):
    """Validate the entire matched run before opening the verification panel."""
    done = json.loads((folder / "done.json").read_text(encoding="utf-8"))
    if not isinstance(done, dict) or set(done) != set(image_train.ARMS):
        raise ValueError("Expected the five completed arms")
    fingerprints = {k: PILOT_FINGERPRINTS[k] for k in ("train", "val")}
    models = {}
    prefix = None
    warmup = None
    for arm in image_train.ARMS:
        path = folder / arm / "final.pt"
        if image_train.sha(path) != done[arm]:
            raise ValueError(f"{arm} checkpoint digest mismatch")
        state = load_snapshot(path)
        expected = image_train.recipe(folder, arm, seed)
        # The training machine's resolved data root need not exist locally.
        root = state["config"]["data"]["root"]
        if not isinstance(root, str) or not (
            Path(root).is_absolute() or PureWindowsPath(root).is_absolute()
        ):
            raise ValueError(f"{arm} requires an absolute training root")
        expected["data"]["root"] = root
        if state["config"] != expected or state.get("fingerprints") != fingerprints:
            raise ValueError(f"{arm} training recipe or pilot fingerprints differ")
        first_two = _warmup(state, arm)
        # The fork copies the full records, including timings and development scores.
        if warmup is not None and first_two != warmup:
            raise ValueError("The five arms must share identical warmup records")
        warmup = first_two
        digest = state.get("prefix")
        if not isinstance(digest, str) or not re.fullmatch("[0-9a-f]{64}", digest):
            raise ValueError(f"{arm} has no valid shared prefix digest")
        if prefix is not None and digest != prefix:
            raise ValueError("The five arms must share the same prefix")
        prefix = digest
        models[arm] = inference_model(state)
    return models


def _vectors(model, data: Resident, layout) -> np.ndarray:
    z = torch.cat([model(x) for x, _ in data.ordered(128)]).cpu().numpy()
    n, views = layout.PER_SPLIT, layout.VIEWS
    if (
        z.shape != (n * views, 512)
        or z.dtype != np.float32
        or not np.allclose(np.linalg.norm(z, axis=1), 1, rtol=0, atol=1e-6)
    ):
        raise ValueError("Expected one finite unit float32 embedding per panel image")
    return z.reshape(n, views, 512)


def run(
    root: Path,
    panel: Path,
    out: Path,
    seed: int,
    device: torch.device,
    *,
    five=False,
    late=None,
):
    if (out / f"seed-{seed}").exists():
        raise FileExistsError("Seed embeddings already exist")
    folder = root / f"seed-{seed}"
    if late is None:
        models = _models(folder, seed)
    else:
        from . import image_late

        models = image_late.verify(folder, late / folder.name, seed)
    if five:
        from . import image_five_panel as layout
    else:
        layout = image_panel
    publish(models, panel, out, seed, device, layout)


@torch.inference_mode()
def publish(models, panel, out, seed, device, layout):
    """Publish a seed only after validating every panel vector from each model."""
    dest = out / f"seed-{seed}"
    if dest.exists():
        raise FileExistsError("Seed embeddings already exist")
    data = {
        name: Resident(split, device)
        for name, split in layout.load_panel(panel).items()
    }
    out.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=out, prefix=".extract-") as tmp:
        stage = Path(tmp)
        for arm in tuple(models):
            model = models.pop(arm).to(device)
            arrays = {name: _vectors(model, data[name], layout) for name in _SPLITS}
            np.savez(stage / f"{arm}.npz", **arrays)
            del model
        stage.rename(dest)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("root", "panel", "out"):
        parser.add_argument("--" + name, required=True, type=Path)
    parser.add_argument("--seed", type=int, required=True, choices=image_train.SEEDS)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--five", action="store_true")
    parser.add_argument(
        "--late", type=Path, help="Extract switched arms instead of the primary five"
    )
    args = parser.parse_args()
    try:
        run(
            args.root,
            args.panel,
            args.out,
            args.seed,
            torch.device(args.device),
            five=args.five,
            late=args.late,
        )
    except (OSError, ValueError, RuntimeError, KeyError, EOFError) as error:
        # Decoder and filesystem exceptions can disclose individual image paths.
        parser.exit(1, f"Embedding extraction failed ({type(error).__name__}).\n")
    print(
        f"Seed {args.seed} completed for {len(image_train.ARMS) if args.late is None else 2} arms."
    )


if __name__ == "__main__":
    main()
