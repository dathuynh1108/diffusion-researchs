"""Build a private, fixed CFP cache. Never execute pickle payloads or export pairs."""

import argparse
import hashlib
import io
import pickletools
import zipfile
from pathlib import Path

import numpy as np
import torch
from PIL import Image

from ..artifacts import inference_model, write_json
from .connectivity_data import CHECKPOINT_SHA256
from .positive_eval import _digest
from .score import TRAINING, checked_snapshot, read, require

ROOT = Path("runs/face-manifold-v1")
SOURCES = {
    "cfp_ff": "f310688d436ec6569e0da801d097198ca8742d71702a5c635ef34e79e105ae02",
    "cfp_fp": "d47cdcfe71efe12ff34438fa2254472f144eaa6f22f8ae7e210410c885fa2e43",
}
MBF = "9cc6e4a75f0e2bf0b1aed94578f144d15175f357bdc05e815e5c4a02b319eb4f"
SOURCE = Path("data/ms1mv2/faces_emore.zip")
MODEL = Path("data/face-pose/buffalo_sc.zip")
SEED = 8723


def parse(raw, digest):
    """Read JPEG strings and the final label vector of these two pinned binaries."""
    require(hashlib.sha256(raw).hexdigest() == digest, "Different pair protocol")
    items, values = [], []
    for op, arg, _ in pickletools.genops(raw):
        if op.name == "BINSTRING":
            items.append(arg.encode("latin1"))
        elif op.name in ("NEWTRUE", "NEWFALSE"):
            values.append(op.name == "NEWTRUE")
    require(len(items) == 14000 and len(values) == 21000 and not any(values[:14000]), "Bad records")
    labels = np.array(values[14000:]).reshape(10, 700)
    require(np.all(labels.sum(1) == 350), "Unbalanced fold")
    return items, labels


def dataset():
    images, index, pairs, y = [], {}, [], []
    with zipfile.ZipFile(SOURCE) as z:
        for name, digest in SOURCES.items():
            items, labels = parse(z.read("faces_emore/" + name + ".bin"), digest)
            y.append(labels)
            ids = []
            for b in items:
                if b not in index:
                    with Image.open(io.BytesIO(b)) as im:
                        require(im.format == "JPEG" and im.size == (112, 112), "Wrong image size")
                        images.append(np.array(im.convert("RGB"), dtype=np.uint8))
                    index[b] = len(images) - 1
                ids.append(index[b])
            pairs.append(np.array(ids).reshape(10, 700, 2))
    require(
        len(images) == 6877 == len({hashlib.sha256(im).digest() for im in images}),
        "Repeated pixels",
    )
    return np.stack(images), np.array(pairs), np.array(y)


def enrollment(pairs, labels):
    """Label-informed grouping only for the custom template tests."""
    frontal = set(pairs[0].flat) | set(pairs[1, :, :, 0].flat)
    profile = set(pairs[1, :, :, 1].flat)
    require(frontal.isdisjoint(profile), "Inconsistent pose roles")
    seen = set()
    groups = []
    rng = np.random.default_rng(SEED)
    for fold, truth in zip(pairs.swapaxes(0, 1), labels.swapaxes(0, 1), strict=True):
        current = set(fold.flat)
        require(current.isdisjoint(seen), "Cross-fold image reuse")
        seen.update(current)
        parent = {k: k for k in current}

        def find(i, parent=parent):
            while i != parent[i]:
                parent[i] = parent[parent[i]]
                i = parent[i]
            return i

        for a, b in fold[truth]:
            parent[find(a)] = find(b)
        require(all(find(i) != find(j) for i, j in fold[~truth]), "Conflict in pair labels")
        buckets = {}
        for i in sorted(current):
            buckets.setdefault(find(i), set()).add(i)
        valid = []
        for ids in buckets.values():
            f, p = sorted(ids & frontal), sorted(ids & profile)
            require(len(f) <= 10 and len(p) <= 4, "Invalid component size")
            if len(f) >= 6 and len(p) >= 3:
                valid.append((rng.permutation(f), rng.permutation(p)))
        groups.append(valid)
    return groups


def mbf_net():
    import onnxruntime as ort

    with zipfile.ZipFile(MODEL) as package:
        raw = package.read("w600k_mbf.onnx")
    require(hashlib.sha256(raw).hexdigest() == MBF, "Different reference encoder")
    opts = ort.SessionOptions()
    opts.intra_op_num_threads = 4
    opts.log_severity_level = 3
    net = ort.InferenceSession(raw, opts, providers=["CPUExecutionProvider"])

    def infer(x):
        result = net.run(None, {net.get_inputs()[0].name: x.numpy()})[0]
        return torch.nn.functional.normalize(torch.from_numpy(result), dim=1)

    return infer, ort.__version__


def local_models():
    yield "A0_frozen", Path("runs/face-positive77-v1/A0/seed-43/last.pt"), "A0", 43
    for arm in ("A0", "A6", "A7"):
        for seed in (42, 43, 44):
            yield (
                f"{arm}_{seed}",
                Path(f"runs/face-long/results/{arm}/seed-{seed}/last.pt"),
                arm,
                seed,
            )


@torch.inference_mode()
def encode(images, net, device):
    parts = []
    for start in range(0, len(images), 128):
        x = torch.from_numpy(images[start : start + 128]).permute(0, 3, 1, 2).contiguous()
        x = x.to(device).float().sub_(127.5).div_(127.5)
        parts.append(net(x).cpu())
    return torch.cat(parts).numpy()


def check(z):
    require(
        z.shape == (6877, 512)
        and z.dtype == np.float32
        and np.all(abs(np.linalg.norm(z, axis=1) - 1) < 1e-5),
        "Bad embedding",
    )


def prepare(output, device):
    if output.exists():
        raise FileExistsError(output)
    torch.set_num_threads(2)
    images, pairs, labels = dataset()
    groups = enrollment(pairs, labels)
    require(sum(map(len, groups)) == 447, "Cohort changed")
    output.mkdir(parents=True)
    np.savez(output / "pairs.npz", pairs=pairs, labels=labels)
    info = {
        "sources": SOURCES,
        "ordered_rgb_sha256": hashlib.sha256(images).hexdigest(),
        "pair_cache": _digest(output / "pairs.npz"),
        "enrollment_counts": list(map(len, groups)),
        "seed": SEED,
        "torch": str(torch.__version__),
        "device": device,
        "numpy": np.__version__,
        "models": {},
    }

    def save(name, weight_sha, z):
        check(z)
        np.save(output / (name + ".npy"), z, allow_pickle=False)
        info["models"][name] = {"weights": weight_sha, "features": hashlib.sha256(z).hexdigest()}
        write_json(output / "metadata.json", info)
        print("Encoded", name, flush=True)

    for name, path, arm, seed in local_models():
        run = read(path.with_name("run.json"))
        require(
            run["fingerprints"] == TRAINING
            and run["config"]["seed"] == seed
            and run["config"]["experiment"] == arm,
            "Different run",
        )
        digest = _digest(path)
        if name == "A0_frozen":
            require(digest == CHECKPOINT_SHA256, "Unexpected E3 encoder")
        net = inference_model(checked_snapshot(path, run, 77)).to(device).eval()
        save(name, digest, encode(images, net, device))
    model, info["ort"] = mbf_net()
    save("MBF", MBF, encode(images, model, "cpu"))


def load(root=ROOT / "cfp"):
    info = read(root / "metadata.json")
    require(
        info["sources"] == SOURCES
        and info["seed"] == SEED
        and info["pair_cache"] == _digest(root / "pairs.npz"),
        "Wrong cache",
    )
    with np.load(root / "pairs.npz", allow_pickle=False) as f:
        pairs, y = f["pairs"], f["labels"]
    groups = enrollment(pairs, y)
    require(
        list(map(len, groups)) == info["enrollment_counts"] and sum(map(len, groups)) == 447,
        "Changed cohort",
    )
    return info, pairs, y, groups


def features(name, info, root=ROOT / "cfp"):
    require(name in {"MBF", *(r[0] for r in local_models())}, "Unknown model")
    pin = {"MBF": MBF, "A0_frozen": CHECKPOINT_SHA256}.get(name)
    if pin is not None:
        require(info["models"][name]["weights"] == pin, "Unexpected reference model")
    z = np.load(root / (name + ".npy"), allow_pickle=False)
    check(z)
    require(hashlib.sha256(z).hexdigest() == info["models"][name]["features"], "Wrong embeddings")
    return z


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--output", type=Path, default=ROOT / "cfp")
    p.add_argument("--device", choices=("cuda", "cpu"), default="cuda")
    prepare(**vars(p.parse_args()))
