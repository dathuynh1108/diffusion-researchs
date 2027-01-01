"""Extract unaugmented A0 or A5v2 training vectors, interleaving the four DigiFace blocks."""

import argparse
import json
import re
from pathlib import Path, PureWindowsPath
from tempfile import TemporaryDirectory

import numpy as np
import torch

from ..artifacts import inference_model, load_snapshot
from ..data import _Folder
from ..prepare_digiface import SPLITS
from . import image_train
from .image_batches import Resident
from .image_extract import _warmup
from .prepare_eval import PILOT_FINGERPRINTS

OWNERS, VIEWS = SPLITS["train"]
ARMS = ("A0", "A5v2")


def _encoder(folder: Path, seed: int, arm: str):
    if arm not in ARMS:
        raise ValueError("Expected A0 or A5v2")
    done = json.loads((folder / "done.json").read_text(encoding="utf-8"))
    if not isinstance(done, dict) or set(done) != set(image_train.ARMS):
        raise ValueError("Expected the five completed arms")
    path = folder / arm / "final.pt"
    if image_train.sha(path) != done[arm]:
        raise ValueError(f"{arm} checkpoint digest mismatch")
    state = load_snapshot(path)
    expected = image_train.recipe(folder, arm, seed)
    root = state["config"]["data"]["root"]
    if not isinstance(root, str) or not (
        Path(root).is_absolute() or PureWindowsPath(root).is_absolute()
    ):
        raise ValueError("Expected an absolute training root")
    expected["data"]["root"] = root
    fingerprints = {k: PILOT_FINGERPRINTS[k] for k in ("train", "val")}
    if state["config"] != expected or state.get("fingerprints") != fingerprints:
        raise ValueError(f"{arm} training recipe or pilot fingerprints differ")
    _warmup(state, arm)
    prefix = state.get("prefix")
    if not isinstance(prefix, str) or not re.fullmatch("[0-9a-f]{64}", prefix):
        raise ValueError(f"Invalid {arm} prefix digest")
    return inference_model(state)


def _rows(train: _Folder) -> np.ndarray:
    """Keep identity order, cycling blocks 0–3 at each numeric rank within block."""
    if not np.array_equal(train.labels, np.repeat(np.arange(OWNERS), VIEWS)):
        raise ValueError("Expected 32 images per training identity")
    slots = np.array([int(p.stem) for p in train.paths]).reshape(OWNERS, VIEWS)
    order = slots.argsort(axis=1)
    ordered = np.take_along_axis(slots, order, axis=1)
    if np.any(np.diff(ordered, axis=1) <= 0) or np.any(
        ordered // 18 != np.repeat(np.arange(4), 8)
    ):
        raise ValueError("Expected eight distinct image indices in each block")
    local = order.reshape(OWNERS, 4, 8).transpose(0, 2, 1).reshape(OWNERS, VIEWS)
    return np.arange(OWNERS)[:, None] * VIEWS + local


@torch.inference_mode()
def run(
    root: Path, data: Path, out: Path, seed: int, device: torch.device, arm: str = "A0"
):
    dest = out / f"seed-{seed}.npy"
    if dest.exists():
        raise FileExistsError("Seed embeddings already exist")
    model = _encoder(root / f"seed-{seed}", seed, arm).to(device)
    # The fingerprint includes the training flip setting. ordered() uses raw RGB.
    train = _Folder(
        data.expanduser() / "train", 0, True, False, set(), set(), cache_rgb=True
    )
    if train.fingerprint != PILOT_FINGERPRINTS["train"]:
        raise ValueError("Training data fingerprint mismatch")
    rows = _rows(train)
    resident = Resident(train, device)
    del train
    z = torch.cat([model(x).cpu() for x, _ in resident.ordered(128)]).numpy()
    if (
        z.shape != (OWNERS * VIEWS, 512)
        or z.dtype != np.float32
        or not np.allclose(np.linalg.norm(z, axis=1), 1, rtol=0, atol=1e-6)
    ):
        raise ValueError("Expected one unit float32 vector per training image")
    out.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=out, prefix=".fit-") as tmp:
        staged = Path(tmp) / dest.name
        np.save(staged, z[rows], allow_pickle=False)
        dest.hardlink_to(staged)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--seed", type=int, required=True, choices=image_train.SEEDS)
    parser.add_argument("--data", type=Path, default=Path("data/face-pilot-v1"))
    parser.add_argument("--arm", choices=ARMS, default="A0")
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    try:
        run(
            args.root,
            args.data,
            args.out,
            args.seed,
            torch.device(args.device),
            args.arm,
        )
    except (OSError, ValueError, RuntimeError, KeyError, EOFError) as error:
        parser.exit(1, f"Training extraction failed ({type(error).__name__}).\n")
    print(
        f"Seed {args.seed} {args.arm} completed for {OWNERS * VIEWS} training images."
    )


if __name__ == "__main__":
    main()
