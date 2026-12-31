"""Exploratory frozen-teacher continuation with a paired development-only ROC."""

import argparse
from pathlib import Path

import numpy as np
import torch

from ..artifacts import write_json
from ..models import build_model
from .connectivity_eval import _write
from .paired_test import _calibrate, _paired_draws, _split, _test_rates
from .score import TRAINING, require
from .transfer_select import selection
from .transfer_step import step
from .transfer_trial import (
    METHODS,
    SNAPSHOTS,
    dataset,
    embed,
    images,
    load_stage,
    restore,
)

SEED = 9287
STEPS = 60
LR = 0.001
DRAWS = 2000
ARMS = METHODS + ("repeat_A0",)


def batches():
    rng = np.random.default_rng(SEED)
    for _ in range(STEPS):
        ids = rng.choice(1400, 16, replace=False)
        yield 32 * ids[:, None] + np.stack([rng.permutation(32)[:24] for _ in ids])


def development_indices():
    ids = np.random.default_rng(SEED + 1).permutation(300)
    return (10 * ids[:, None] + np.arange(10)).reshape(2, -1)


def freeze(model, train, device):
    batches_and_choices, diagnostics = [], []
    for i, indices in enumerate(batches(), 1):
        x = images(train, indices, device)
        views = embed(model, x).reshape(16, 24, -1)
        selected, stats = selection(views.cpu(), SEED + i)
        require(set(selected) == set(METHODS) - {"A0"}, "Missing teacher")
        batches_and_choices.append((indices[:, :8].copy(), selected))
        diagnostics.append({"step": i, **stats})
        if i % 15 == 0:
            print(f"Froze {i}/{STEPS} teacher batches", flush=True)
    return batches_and_choices, diagnostics


def branch(model, opt, train, device, plan, method):
    rows = []
    for i, (idx, selected) in enumerate(plan, 1):
        x = images(train, idx, device)
        labels = torch.as_tensor(idx.ravel() // 32, device=device)
        triples = None if method in ("A0", "repeat_A0") else selected[method]
        d = step(model.train(), opt, x, labels, triples, lr=LR, ratio=0.1)
        require(np.isfinite(list(d.values())).all(), "Non-finite update")
        rows.append({"method": method, "step": i, **d})
    return rows


def evaluate(outputs, labels, draws=DRAWS):
    """Each output has two equally sized halves with unrelated people in each."""
    cal, dev = (_split(x) for x in labels)
    samples = _paired_draws(cal, dev, draws, SEED + 2)
    require(len(samples) == draws + 1, "Degenerate bootstrap draw")
    target = np.array([0.001])
    results, rows, differences = {}, [], []
    _, positives, negatives = samples[0][1]
    for name, (left, right) in outputs.items():
        boundaries = _calibrate(left, cal, samples, target)
        rates, [ranking] = _test_rates(right, dev, samples, boundaries, target)
        results[name] = rates[:, 0, :]
        tar, far = results[name][0]
        rows.append(
            {
                "method": name,
                "threshold": np.nextafter(-boundaries[0, 0], np.inf),
                "genuine_pairs": positives,
                "impostor_pairs": negatives,
                "true_accepts": round(tar * positives),
                "false_accepts": round(far * negatives),
                "tar": tar,
                "far": far,
                "ranking_tar": ranking["tar"],
                "ranking_far": ranking["far"],
            }
        )
    for control in ("A0", "hard", "centroid", "rewired"):
        for name, rates in results.items():
            if name == control:
                continue
            diff = rates - results[control]
            lo, hi = np.quantile(diff[1:], [0.025, 0.975], axis=0)
            differences.append(
                {
                    "method": name,
                    "control": control,
                    "delta_tar": diff[0, 0],
                    "low_tar": lo[0],
                    "high_tar": hi[0],
                    "delta_far": diff[0, 1],
                    "low_far": lo[1],
                    "high_far": hi[1],
                }
            )
    return rows, differences


def run(root, folder, output, device):
    if output.exists():
        raise FileExistsError(output)
    torch.set_num_threads(2)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.manual_seed(SEED)
    snapshot = load_stage(root, 30)
    model = build_model(snapshot["config"]["model"], 1400).to(device)
    train, dev = dataset(folder)
    ix = development_indices()
    labels = np.asarray(dev.labels)[ix]
    require(not np.intersect1d(*labels).size, "Calibration leakage")

    def readout():
        return [embed(model, images(dev, half, device)).cpu() for half in ix]

    restore(model, snapshot, device)
    outputs = {"initial": readout()}
    plan, choices = freeze(model, train, device)
    updates = []
    for method in ARMS:
        opt = restore(model, snapshot, device)
        updates.extend(branch(model, opt, train, device, plan, method))
        del opt
        outputs[method] = readout()
        print(f"Finished {method}", flush=True)
    rates, differences = evaluate(outputs, labels)
    replay_error = max(
        float((x - y).abs().max()) for x, y in zip(outputs["A0"], outputs["repeat_A0"], strict=True)
    )
    output.mkdir(parents=True)
    _write(output / "updates.csv", updates)
    _write(output / "choices.csv", choices)
    _write(output / "rates.csv", rates)
    _write(output / "contrasts.csv", differences)
    write_json(
        output / "metadata.json",
        {
            "seed": SEED,
            "stage": 30,
            "checkpoint_sha256": SNAPSHOTS[30][1],
            "splits": TRAINING,
            "steps": STEPS,
            "lr": LR,
            "auxiliary_ratio": 0.1,
            "paired_identity_draws": DRAWS,
            "max_abs_replay_error": replay_error,
            "device": torch.cuda.get_device_name() if device == "cuda" else device,
            "torch": str(torch.__version__),
            "numpy": np.__version__,
            "tf32": False,
        },
    )


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root", type=Path, default=Path("runs"))
    p.add_argument("--folder", type=Path, default=Path("data/face-pilot-v1"))
    p.add_argument("--output", type=Path, default=Path("runs/face-review-v1/short"))
    p.add_argument("--device", choices=("cuda", "cpu"), default="cuda")
    run(**vars(p.parse_args()))


if __name__ == "__main__":
    main()
