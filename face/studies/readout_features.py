"""Replay the A0 spatial map and affine readout. Local caches contain no images."""

import argparse
import copy
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import torch

from . import (
    channel_resplit,
    channel_screen,
    channel_transfer,
    image_fit_data,
    image_train,
    metric_study,
    pose_augment,
    transfer_features,
)
from .channel_conditions import REPORT, row
from .image_batches import _normalize
from .quality_alignment import _unit


def folder(runs, subset):
    return runs / "quality" / f"readout-{subset}"


def source(runs, panel, seed, subset):
    train, val, _ = channel_transfer.split(panel)
    if subset == "dev":
        ids = np.r_[train, val]
        expected = channel_resplit._development(runs, panel, seed)
    elif subset == "check":
        ids = channel_screen.screen(runs, panel)[0][2]
        expected = tuple(
            x[ids, :1] for x in channel_transfer.features(runs, panel, seed)
        )
    else:
        raise ValueError("Expected dev or check subset")
    return ids, expected


@torch.inference_mode()
def extract(model, pixels, device):
    """Preserve channel-major spatial layout for exact folding into the last FC."""
    if pixels.dtype != np.uint8 or pixels.shape[-3:] != (112, 112, 3):
        raise ValueError("Expected uint8 RGB")
    batch = pixels.reshape(-1, 112, 112, 3)
    x = np.empty((len(batch), 512, 49), dtype=np.float32)
    y = np.empty((len(batch), 512), dtype=np.float32)
    spatial, fc = model.encoder[:12], model.encoder[12:]
    for i in range(0, len(batch), 96):
        rgb = torch.from_numpy(np.ascontiguousarray(batch[i : i + 96])).to(device)
        maps = spatial(_normalize(rgb))
        x[i : i + 96] = maps.flatten(2).cpu().numpy()
        y[i : i + 96] = fc(maps).cpu().numpy()
    if not np.isfinite(x).all() or not np.isfinite(y).all():
        raise ValueError("Invalid readout replay")
    return x.reshape(*pixels.shape[:-3], 512, 49), y.reshape(*pixels.shape[:-3], 512)


def cache_one(runs, panel, seed, subset, device, path):
    source_dir = runs / f"graph_full/results/seed-{seed}"
    ref = row(REPORT / "layers/audit.csv", panel=panel, seed=seed)
    layers = runs / f"quality/layers/{panel}-{seed}.npz"
    if (
        image_train.sha(layers) != ref["features"]
        or image_train.sha(source_dir / "A0/final.pt") != ref["checkpoint"]
    ):
        raise ValueError("Unexpected archived layers or checkpoint")
    ids, (z, u) = source(runs, panel, seed, subset)
    pixels = transfer_features._crops(runs, panel)[ids]
    cpu = image_fit_data._encoder(source_dir, seed, "A0").eval()
    model = copy.deepcopy(cpu).to(device)
    mx = my = mz = mu = 0.0
    xs, ys = [], []
    for j, key in enumerate(transfer_features.VIEWS[: z.shape[1]]):
        rgb = pixels if not j else pose_augment.transform(pixels, key)
        x, y = extract(model, rgb, device)
        sample = np.array([0, 1, -2, -1])
        xc, yc = extract(cpu, rgb.reshape(-1, 112, 112, 3)[sample], torch.device("cpu"))
        for remote, local, name in (
            (x.reshape(-1, 512 * 49)[sample], xc.reshape(4, -1), "x"),
            (y.reshape(-1, 512)[sample], yc, "y"),
        ):
            err = np.max(
                np.linalg.norm(remote - local, axis=-1) / np.linalg.norm(local, axis=-1)
            )
            if name == "x":
                mx = max(mx, err)
            else:
                my = max(my, err)
        mz = max(mz, np.linalg.norm(_unit(y) - z[:, j], axis=-1).max())
        mu = max(mu, np.abs(x.mean(-1, dtype=float) - u[:, j]).max())
        xs.append(x)
        ys.append(y)
    if max(mx, my, mz, mu) > 1e-4:
        raise ValueError("Spatial or affine reference drift")
    with path.open("xb") as dest:
        path.chmod(0o600)
        np.savez(dest, x=np.stack(xs, axis=1), y=np.stack(ys, axis=1))
    return {
        "panel": panel,
        "seed": seed,
        "subset": subset,
        "device": str(device),
        "owners": len(ids),
        "images": z.size // 512,
        "cpu_images": 4 * z.shape[1],
        "map_relative_l2": mx,
        "affine_relative_l2": my,
        "unit_l2": mz,
        "channel_abs": mu,
        "sha256": image_train.sha(path),
    }


def load(runs, panel, seed, subset="dev"):
    root = folder(runs, subset)
    path = root / f"{panel}-{seed}.npz"
    ref = row(root / "audit.csv", panel=panel, seed=seed, subset=subset)
    if image_train.sha(path) != ref["sha256"]:
        raise ValueError("Readout file changed")
    with np.load(path, allow_pickle=False) as data:
        x, y = data["x"], data["y"]
    if x.shape != (*y.shape, 49) or y.shape != (
        int(ref["owners"]),
        3 if subset == "dev" else 1,
        10,
        512,
    ):
        raise ValueError("Unexpected activation layout")
    return x, y.astype(float)


def run(runs, subset, device):
    out = folder(runs, subset)
    if out.exists():
        raise FileExistsError(out)
    with TemporaryDirectory(dir=out.parent) as tmp:
        stage = Path(tmp)
        audit = []
        for panel in ("muct", "fei"):
            for seed in image_train.SEEDS:
                record = cache_one(
                    runs, panel, seed, subset, device, stage / f"{panel}-{seed}.npz"
                )
                audit.append(record)
                print(panel, seed, record["images"], flush=True)
        metric_study._save(stage / "audit.csv", audit)
        stage.rename(out)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--runs", type=Path, default=Path("runs"))
    parser.add_argument("--subset", choices=("dev", "check"), required=True)
    parser.add_argument("--device", type=torch.device, default="mps")
    torch.set_num_threads(2)
    run(**vars(parser.parse_args()))
