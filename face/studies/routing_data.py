"""Prepare a private routing cache for the CPU study or its optional CUDA replay."""

import argparse
import hashlib
import platform
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import torch

from ..artifacts import inference_model, write_json
from ..data import _Folder
from . import connectivity_data as data
from . import prepare_eval as prior
from .positive_eval import _digest
from .score import TRAINING, checked_snapshot, read, require
from .support_replication import subjects

ARCHIVE = "subjects_8000-9999_72_imgs.zip"
SHA256 = "9510e30f07eb3ec523df95cf83fa5401a3a8fd0c9c0970fbb548d1d2718b9651"
PEOPLE = range(8000, 9600)
PART4 = "ba93801cf5e7d01b6117216c2207e7174b1ecd5d8b09633ab1c5284d6bfe925a"
PART2 = "513adbd117142f4ea0c1c19cd71f6e8960c67c029fe578cb8f1d258e57590ced"


def _inventory(folder):
    """One reader, so verification can overlap with five-thread CPU inference."""
    ids, pixels = set(), set()
    for name, offset in (("train", 0), ("val", 1400), ("test", 1700)):
        ds = _Folder(folder / "face-pilot-v1" / name, offset, name == "train", False, ids, pixels)
        require(ds.fingerprint == prior.PILOT_FINGERPRINTS[name], "Pilot changed")
    for name, offset in prior.OFFSETS.items():
        ds = _Folder(folder / "face-long-eval-v1" / name, offset, False, False, ids, pixels)
        require(ds.fingerprint == prior.FRESH_FINGERPRINTS[name], "Prior panel changed")
    data._external(folder / "face-confirm-v1", ids, pixels)
    archives = folder / "digiface1m" / "archives"
    require(
        data._fresh(archives / data.ARCHIVE, ids, pixels).digest.hexdigest() == PART4,
        "Part 4 changed",
    )
    remaining = subjects(ids)
    panel = data.read_views(archives / prior.ARCHIVE, ids, pixels, remaining, prior.SHA256)
    require(panel.digest.hexdigest() == PART2, "Replication images changed")
    require(ids == set(map(str, range(8000))) and len(pixels) == 140800, "Prior inventory mismatch")
    print("Verified previous 8,000 identities and 140,800 images", flush=True)
    return ids, pixels


def _fresh(folder):
    ids, pixels = set(), set()
    panel = data.read_views(
        folder / "digiface1m" / "archives" / ARCHIVE, ids, pixels, PEOPLE, SHA256
    )
    require(ids == set(map(str, PEOPLE)) and len(pixels) == 32000, "Routing inventory mismatch")
    require(panel.labels == [s for s in PEOPLE for _ in range(20)], "Unexpected input order")
    return panel, ids, pixels


def _disjoint(old, ids, pixels):
    require(ids.isdisjoint(old[0]), "Repeated routing identity")
    require(pixels.isdisjoint(old[1]), "Repeated decoded routing pixels")


def _encode(net, panel, device):
    start = time.perf_counter()
    pieces = []
    for i in range(0, len(PEOPLE), 160):
        block = data._Panel()
        block.rgb = panel.rgb[20 * i : 20 * (i + 160)]
        block.labels = panel.labels[20 * i : 20 * (i + 160)]
        z, _ = data._encode(net, block, PEOPLE[i : i + 160], 20, device, 128)
        pieces.append(z)
        print(f"Encoded {i + 160}/1600 in {time.perf_counter() - start:.1f}s", flush=True)
    return np.concatenate(pieces)


def prepare(folder, model_path, output, device="cpu"):
    if output.exists():
        raise FileExistsError(output)
    require(_digest(model_path) == data.CHECKPOINT_SHA256, "Incorrect A0 endpoint")
    run = read(model_path.with_name("run.json"))
    cfg = run["config"]
    require(cfg["experiment"] == "A0" and cfg["seed"] == 43, "Unexpected model")
    require(run["fingerprints"] == TRAINING, "Training data mismatch")
    net = inference_model(checked_snapshot(model_path, run, 77))
    if device == "cuda":
        torch.backends.cudnn.allow_tf32 = True
        torch.backends.cuda.matmul.allow_tf32 = False
        net.to(device)
    else:
        net.to(memory_format=torch.channels_last)
    with ThreadPoolExecutor(max_workers=1) as pool:
        old = pool.submit(_inventory, folder)
        panel, ids, pixels = _fresh(folder)
        print(f"Verified 32,000 new images, starting {device} extraction", flush=True)
        z = _encode(net, panel, device)
        _disjoint(old.result(), ids, pixels)
    output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=output.parent) as temp:
        staging = Path(temp)
        path = staging / "embeddings.npy"
        np.save(path, z, allow_pickle=False)
        meta = {
            "shape": list(z.shape),
            "dtype": str(z.dtype),
            "sha256": hashlib.sha256(z).hexdigest(),
            "embeddings_sha256": _digest(path),
            "ordered_rgb_sha256": panel.digest.hexdigest(),
            "source_sha256": SHA256,
            "archive": ARCHIVE,
            "checkpoint_sha256": data.CHECKPOINT_SHA256,
            "training_fingerprints": TRAINING,
            "training_seed": 43,
            "epoch": 77,
            "experiment": "A0",
            "view_seed": data.SEED,
            "first_id": PEOPLE[0],
            "last_id": PEOPLE[-1],
            "identities_checked": len(ids) + len(old.result()[0]),
            "unique_images_checked": len(pixels) + len(old.result()[1]),
            "device": device,
            "threads": torch.get_num_threads(),
            "batch_size": 128,
            "memory_format": "channels_last" if device == "cpu" else "contiguous",
            "numpy": np.__version__,
            "python": platform.python_version(),
            "torch": str(torch.__version__),
        }
        if device == "cuda":
            meta.update(gpu=torch.cuda.get_device_name(), cudnn_tf32=True, matmul_tf32=False)
        write_json(staging / "metadata.json", meta)
        staging.rename(output)
    print(f"Saved verified private {device} cache", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--folder", type=Path, default=Path("data"))
    parser.add_argument(
        "--model-path", type=Path, default=Path("runs/face-positive77-v1/A0/seed-43/last.pt")
    )
    parser.add_argument("--output", type=Path, default=Path("runs/face-review-v1/routing_data"))
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    torch.set_num_threads(5)
    torch.set_num_interop_threads(1)
    prepare(**vars(parser.parse_args()))


if __name__ == "__main__":
    main()
