"""Fold the seed-42 spatial and extended ArcFace heads, then replay real pixels."""

import argparse
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import torch

from . import (
    channel_screen,
    image_fit_data,
    image_train,
    metric_study,
    readout,
    readout_budget,
    readout_budget_check,
    readout_check,
    readout_export,
    readout_fold,
    readout_joint,
    readout_replay,
    transfer_features,
)
from .channel_conditions import REPORT, row
from .quality_alignment import _unit

METHODS = ("spatial", "long", "warm")
SEED = 42


def parameters(block, maps, f, choice):
    """Centering on original training images absorbs the affine intercept."""
    method = choice["method"]
    if method not in METHODS:
        raise ValueError("Expected a selected spatial or extended ArcFace method")
    weight = f.copy()
    if method != "long":
        _, _, head = block.adapt("spatial", ridge=float(choice["ridge"]))
        weight -= head.update(maps)
    if method != "spatial":
        source = "spatial" if method == "warm" else "affine"
        weight += readout_joint.parameter_delta(
            block, maps, float(choice["rate"]), int(choice["step"]), source
        )
    model, res = readout_budget_check.replay(block, choice)
    a = model.matrix(float(choice["strength"]))
    weight = weight @ a
    bias = -maps[:, 0].mean((0, 1), dtype=float).ravel() @ weight
    return weight, bias, _unit(res @ a)


def pixels(runs, panel):
    if panel == "pgu":
        x = readout_check.external_pixels(runs)
        fit, _, check = readout_budget.pgu_split()
    else:
        x = transfer_features._crops(runs, panel)
        fit, _, check = channel_screen.screen(runs, panel)[0]
    return x[fit[:2]].reshape(-1, 112, 112, 3)[:8], x[check]


def export_panel(runs, panel, device, model, stage):
    check = readout_budget_check.held(runs, panel, SEED)
    data, (fit, val) = readout_budget.development(runs, panel, SEED)
    block = readout.Inputs.build(*data).block(fit, val)
    train = data[0][fit]
    block = readout_budget_check.append_held(block, train, check)
    del data, check
    f, _ = readout_fold.affine(model)
    sample, test = pixels(runs, panel)
    for method in METHODS:
        choice = readout_budget_check.config(panel, SEED, method)
        weight, bias, expected = parameters(block, train, f, choice)
        path = stage / f"{panel}-{method}-{SEED}.pt"
        with torch.inference_mode():
            folded = readout_fold.fold(model, weight, bias)
            record = readout_export._export(folded, sample, path)
            actual = readout_replay.infer(path, device, test)
        err = np.linalg.norm(actual - expected[len(val) :], axis=-1).max()
        if not np.isfinite(err) or err > 1e-4:
            raise ValueError(f"Folded output drift for {panel} {method}: {err}")
        cut = float(choice["cut"])
        point, _ = readout_replay.counts(actual, cut)
        ref, _ = readout_replay.counts(expected[len(val) :], cut)
        yield {
            "panel": panel,
            "method": method,
            "seed": SEED,
            **record,
            "replay_device": str(device),
            "test_images": len(test) * block.views,
            "max_l2": err,
            "cut": cut,
            "strict": float(choice["strict"]),
            **point,
            "log_tar_diff": point["log_tar"] - ref["log_tar"],
            "ta_diff": point["ta"] - ref["ta"],
            "fa_diff": point["fa"] - ref["fa"],
        }
        print(panel, method, err, flush=True)


def run(runs, device, out):
    if out.exists():
        raise FileExistsError(out)
    folder = runs / f"graph_full/results/seed-{SEED}"
    reference = row(REPORT / "layers/audit.csv", panel="muct", seed=SEED)
    if image_train.sha(folder / "A0/final.pt") != reference["checkpoint"]:
        raise ValueError("Checkpoint mismatch")
    model = image_fit_data._encoder(folder, SEED, "A0").eval()
    out.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=out.parent) as tmp:
        stage = Path(tmp)
        rows = []
        for panel in readout_budget.PANELS:
            rows.extend(export_panel(runs, panel, device, model, stage))
        metric_study._save(stage / "audit.csv", rows)
        stage.rename(out)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--runs", type=Path, default=Path("runs"))
    parser.add_argument("--device", type=torch.device, default="mps")
    parser.add_argument("--out", type=Path, required=True)
    torch.set_num_threads(2)
    run(**vars(parser.parse_args()))
