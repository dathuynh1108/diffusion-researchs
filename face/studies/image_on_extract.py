"""Extract ordered FP32 embeddings from a completed activation study."""

import argparse
from pathlib import Path

import torch

from ..artifacts import write_json
from . import (
    image_extract,
    image_five_panel,
    image_on,
    image_panel,
    image_reserve,
    image_train,
)

PANELS = {"main": image_panel, "five": image_five_panel, "reserve": image_reserve}


def run(root, panel, protocol, out, seed, device):
    base = root / f"seed-{seed}"
    models = image_on.verify(base, seed)
    hashes = {arm: image_train.sha(base / arm / "final.pt") for arm in models}
    image_extract.publish(models, panel, out, seed, device, PANELS[protocol])
    write_json(
        out / base.name / "provenance.json",
        {
            "protocol": protocol,
            "panel_sha256": image_train.sha(panel / "manifest.json"),
            "models": hashes,
            "embeddings": {
                arm: image_train.sha(out / base.name / f"{arm}.npz") for arm in hashes
            },
        },
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("root", "panel", "out"):
        parser.add_argument("--" + name, type=Path, required=True)
    parser.add_argument("--protocol", choices=PANELS, required=True)
    parser.add_argument("--seed", type=int, choices=image_train.SEEDS, required=True)
    parser.add_argument("--device", type=torch.device, default="cuda:0")
    run(**vars(parser.parse_args()))
