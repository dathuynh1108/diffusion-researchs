"""Extract private endpoint and gallery arrays for the matched connectivity study."""

import argparse
import hashlib
import io
import platform
import random
import zipfile
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import torch
from PIL import Image

from ..artifacts import inference_model, write_json
from ..data import SIZE, _Images
from ..evaluate import extract
from . import prepare_confirm as confirm
from .positive_eval import _digest
from .score import TRAINING, checked_snapshot, read, require

ARCHIVE = "subjects_6000-7999_72_imgs.zip"
ARCHIVE_SHA256 = "227ab9f733a7b2e4952b283774e83f461484c55d177a185e86d0b69e82d71964"
CHECKPOINT_SHA256 = "902de0b95323b537b2e7b664baa90013ed661f538319b30b2deb166b7a6bde94"
SEED = 2029
FRESH = range(6000, 8000)
EXTERNAL = range(4000, 6000)


def indices(subject, available, endpoints):
    """Return all query indices first, then reference indices, each in block order."""
    rng = random.Random(f"{SEED}:{subject}")
    numbers = sorted(available)
    require(len(set(numbers)) == len(numbers), "Repeated source index")
    require(all(0 <= n < 72 for n in numbers), "Invalid source index")
    queries, gallery = [], []
    for block in range(4):
        pool = [n for n in numbers if n // 18 == block]
        require(len(pool) >= endpoints + 2, "Incomplete filename block")
        rng.shuffle(pool)
        queries.extend(pool[:endpoints])
        gallery.extend(pool[endpoints : endpoints + 2])
    return queries + gallery


class _Panel(_Images):
    """Re-use the training project's evaluation transform with in-memory RGB."""

    def __init__(self):
        super().__init__(flip=False)
        self.rgb = []
        self.digest = hashlib.sha256()

    def add(self, subject, index, image, *, seen=None):
        fingerprint = hashlib.sha256(image).digest()
        if seen is not None:
            require(fingerprint not in seen, "Duplicate decoded image")
            seen.add(fingerprint)
        self.digest.update(f"{subject}/{index}.png\0".encode() + fingerprint)
        self.labels.append(subject)
        self.rgb.append(image)

    def _pixels(self, index):
        return self.rgb[index]


def _external(data, ids, pixels):
    require(read(data / "manifest.json") == confirm._manifest(), "Changed confirmation manifest")
    source = {}
    for name, subjects in confirm._subjects().items():
        ds = confirm._verified_split(data, name, subjects, ids, pixels, cache=True)
        for path, image in zip(ds.paths, ds.cache, strict=True):
            source.setdefault(int(path.parent.name), {})[int(path.stem)] = image
    require(sorted(source) == list(EXTERNAL), "Unexpected external IDs")
    panel = _Panel()
    for subject in EXTERNAL:
        for index in indices(subject, source[subject], 0):
            # All external pixels were already checked in _verified_split.
            panel.add(subject, index, source[subject][index])
    return panel


def _fresh(archive, ids, pixels):
    return read_views(archive, ids, pixels, FRESH, ARCHIVE_SHA256)


def read_views(archive, ids, pixels, subjects, digest):
    require(_digest(archive) == digest, "Changed DigiFace archive")
    panel = _Panel()
    with zipfile.ZipFile(archive) as z:
        for subject in subjects:
            require(str(subject) not in ids, "Repeated subject")
            ids.add(str(subject))
            for index in indices(subject, range(72), 3):
                with Image.open(io.BytesIO(z.read(f"{subject}/{index}.png"))) as image:
                    require(image.format == "PNG" and image.size == (SIZE, SIZE), "Invalid PNG")
                    rgb = np.array(image.convert("RGB"), dtype=np.uint8)
                panel.add(subject, index, rgb, seen=pixels)
    return panel


def _encode(net, panel, subjects, views, device, batch_size):
    z, labels = extract(net, panel, device, batch_size)
    require(labels.tolist() == [s for s in subjects for _ in range(views)], "Unexpected order")
    require(z.shape == (len(labels), 512) and z.dtype == torch.float32, "Invalid embedding")
    require(torch.all((z.norm(dim=1) - 1).abs() < 1e-5), "Non-unit or non-finite embedding")
    array = z.reshape(len(subjects), views, 512).numpy()
    return array, {
        "shape": list(array.shape),
        "dtype": str(array.dtype),
        "ordered_rgb_sha256": panel.digest.hexdigest(),
        "sha256": hashlib.sha256(array).hexdigest(),
    }


def prepare(root, data, output, device):
    for name in ("embeddings.npz", "metadata.json"):
        if (output / name).exists():
            raise FileExistsError(output / name)
    path = root / "A0" / "seed-43" / "last.pt"
    require(_digest(path) == CHECKPOINT_SHA256, "Expected the fixed A0 checkpoint")
    run = read(path.with_name("run.json"))
    cfg = run["config"]
    require(cfg["experiment"] == "A0" and cfg["seed"] == 43, "Unexpected model")
    require(run["fingerprints"] == TRAINING, "Training data mismatch")
    net = inference_model(checked_snapshot(path, run, 77)).to(device)
    batch_size = cfg["eval"]["batch_size"]
    ids, pixels = confirm._prior_inventory(data / "face-pilot-v1", data / "face-long-eval-v1")
    external, reference = _encode(
        net, _external(data / "face-confirm-v1", ids, pixels), EXTERNAL, 8, device, batch_size
    )
    require((len(ids), len(pixels)) == (5000, 80800), "Incomplete previous inventory")
    print("Verified previous cohorts and encoded external references", flush=True)
    archive = data / "digiface1m" / "archives" / ARCHIVE
    views, fresh = _encode(net, _fresh(archive, ids, pixels), FRESH, 20, device, batch_size)
    require((len(ids), len(pixels)) == (7000, 120800), "Incomplete joint inventory")
    output.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=output) as tmp:
        cache = Path(tmp) / "embeddings.npz"
        np.savez(cache, views=views, external=external)
        provenance = {
            "checkpoint_sha256": CHECKPOINT_SHA256,
            "model": cfg["model"],
            "experiment": "A0",
            "epoch": 77,
            "training_seed": 43,
            "training_fingerprints": TRAINING,
            "device": torch.cuda.get_device_name() if device == "cuda" else "cpu",
            "python": platform.python_version(),
            "torch": str(torch.__version__),
            "numpy": np.__version__,
            "cuda": torch.version.cuda,
            "batch_size": batch_size,
            "inference": "112x112 aligned RGB, (x-127.5)/127.5, no flip, eval, float32 I/O, unit norm",
            "cudnn_allow_tf32": torch.backends.cudnn.allow_tf32 if device == "cuda" else None,
            "matmul_allow_tf32": torch.backends.cuda.matmul.allow_tf32
            if device == "cuda"
            else None,
            "archive": ARCHIVE,
            "archive_sha256": ARCHIVE_SHA256,
            "external_split_fingerprints": confirm.CONFIRM_FINGERPRINTS,
            "unique_source_ids_checked": len(ids),
            "unique_decoded_images_checked": len(pixels),
            "sampling_seed": SEED,
            "selection": "Ascending source IDs. Shuffle each filename block of 18 independently "
            "in sequence per subject. Three endpoints then two gallery views per block "
            "for part 4. Two gallery views per block from the previous part 3 cohorts.",
            "views": fresh,
            "external": reference,
            "embeddings_sha256": _digest(cache),
        }
        cache.rename(output / cache.name)
        write_json(output / "metadata.json", provenance)
    print("Verified disjoint fresh cohort and saved private embeddings", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path("runs/face-positive77-v1"))
    parser.add_argument("--data", type=Path, default=Path("data"))
    parser.add_argument("--output", type=Path, default=Path("runs/face-connectivity-v1"))
    parser.add_argument("--device", choices=("cuda", "cpu"), default="cuda")
    torch.set_num_threads(2)
    prepare(**vars(parser.parse_args()))


if __name__ == "__main__":
    main()
