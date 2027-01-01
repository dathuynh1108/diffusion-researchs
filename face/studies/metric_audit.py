"""Verify source identity, ordering and recomputation for the part-5 experiment."""

import argparse
from pathlib import Path

import numpy as np
import torch

from ..data import _Folder
from . import image_extract, image_fit_data, image_train, metric_panel, metric_study
from .prepare_eval import PILOT_FINGERPRINTS


def _replay(model, dataset, vectors, order=None):
    rows = np.linspace(0, len(dataset) - 1, 16, dtype=int)
    indices = rows if order is None else order[rows]
    images = torch.stack([dataset[int(i)][0] for i in indices])
    ref = model(images).numpy()
    cached = vectors.reshape(-1, 512)[rows]
    delta = float(np.linalg.norm(ref - cached, axis=1).max())
    if not np.isfinite(delta) or delta > 1e-3:
        raise ValueError("Stored vectors do not match the CPU replay")
    return delta


@torch.inference_mode()
def run(original, work, data, out):
    rows = []
    pilot = data / "face-pilot-v1" / "train"
    train = _Folder(pilot, 0, True, False, set(), set())
    if train.fingerprint != PILOT_FINGERPRINTS["train"]:
        raise ValueError("Changed pilot")
    # _Folder's fingerprint needs the training flag, inference uses raw images.
    train.flip = False
    order = image_fit_data._rows(train).ravel()
    panel = metric_panel.load_panel(data / "face-metric")
    for seed in image_train.SEEDS:
        folder = f"seed-{seed}"
        models = image_extract._models(original / "results" / folder, seed)
        for key, arm in (("fit", "A0"), ("fresh", "A0"), ("supcon", "U")):
            if key == "fit":
                path = original / "fit" / (folder + ".npy")
                arrays = {"train": np.load(path, allow_pickle=False)}
            else:
                path = work / key / (folder + ".npz")
                val, test = metric_study._load(path, metric_study.LAYOUT["fresh"])
                arrays = {"val": val, "test": test}
            source = image_train.sha(path)
            checkpoint = image_train.sha(
                original / "results" / folder / arm / "final.pt"
            )
            for split, x in arrays.items():
                delta = _replay(
                    models[arm],
                    train if split == "train" else panel[split],
                    x,
                    order if split == "train" else None,
                )
                rows.append(
                    {
                        "seed": seed,
                        "arm": arm,
                        "split": split,
                        "checked": 16,
                        "max_l2": delta,
                        "checkpoint_sha256": checkpoint,
                        "vectors_sha256": source,
                    }
                )
        print(seed, flush=True)
    metric_study._save(out, rows)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("original", "work", "data", "out"):
        parser.add_argument("--" + key, type=Path, required=True)
    torch.set_num_threads(2)
    run(**vars(parser.parse_args()))
