"""Post hoc shift diagnostic on the existing affine WCCN baseline only.

Ablate centering and whitening, without using target labels or estimates to
adapt any model or threshold. Reuse the selected source affine strength.
"""

import argparse
from pathlib import Path

import numpy as np
import torch

from . import (
    channel_transfer,
    image_fit_data,
    image_train,
    metric_study,
    readout_check,
    readout_dev,
    readout_features,
    readout_replay,
)
from .channel_conditions import REPORT, row
from .quality_alignment import _unit


def ablate(fit, val, target, strength):
    head = channel_transfer.fit(fit, np.zeros_like(fit), "matched")
    matrix = head.matrix(strength)
    for center, whiten in ((False, False), (True, False), (False, True), (True, True)):
        a, b = val, target
        if center:
            a, b = a - head.mu_z, b - head.mu_z
        if whiten:
            a, b = a @ matrix, b @ matrix
        a, b = _unit(a), _unit(b)
        area, cut, _ = channel_transfer.calibrate(
            channel_transfer.pairs(a, np.ones((5, 5), bool))
        )
        source, _ = readout_replay.counts(a, cut)
        external, _ = readout_replay.counts(b, cut)
        yield {
            "center": int(center),
            "whiten": int(whiten),
            "cut": cut,
            "val_log_tar": area,
            "val_fmr": source["fmr"],
            "val_neg_mean": source["neg_mean"],
            "pgu_log_tar": external["log_tar"],
            "pgu_fmr": external["fmr"],
            "pgu_neg_mean": external["neg_mean"],
        }


def run(runs, out, device):
    if out.exists():
        raise FileExistsError(out)
    pixels = readout_check.external_pixels(runs)
    rows = []
    for seed in image_train.SEEDS:
        source = runs / f"graph_full/results/seed-{seed}"
        if (
            image_train.sha(source / "A0/final.pt")
            != row(REPORT / "layers/audit.csv", panel="muct", seed=seed)["checkpoint"]
        ):
            raise ValueError("Unexpected checkpoint")
        model = image_fit_data._encoder(source, seed, "A0").eval().to(device)
        y = readout_features.extract(model, pixels, device)[1].astype(float)
        for panel, strength in (("muct", 100), ("fei", 30)):
            _, train, val = next(readout_dev.partition(runs, panel))
            dev = readout_features.load(runs, panel, seed)[1]
            for r in ablate(dev[train], dev[val, 0], y, strength):
                rows.append({"source": panel, "seed": seed, "strength": strength, **r})
    out.mkdir(parents=True)
    metric_study._save(out / "shift.csv", rows)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--runs", type=Path, default=Path("runs"))
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--device", type=torch.device, default="mps")
    torch.set_num_threads(2)
    run(**vars(parser.parse_args()))
