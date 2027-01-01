"""Conditional transfer check: fit on LFW owners with 3–4 images and score CFP.

Use the SINGLE owner splits and paired bootstrap. No CFP measurements enter
the fitted metrics. Only aggregate scores and paired differences are exported.
"""

import argparse
from pathlib import Path

import numpy as np

from ..reviews.teacher_study.analysis.benchmark import write
from ..reviews.teacher_study.analysis.cfp import load
from ..reviews.teacher_study.analysis.compact_eval import contrasts, evaluate, scores
from ..reviews.teacher_study.analysis.compact_head import CompactHead
from ..reviews.teacher_study.analysis.compact_teacher import references
from ..reviews.teacher_study.analysis.single_data import training
from .metric_head import fit

WIDTH = 128
DRAWS = 2000
CONTROLS = ("raw", "pca", "wccn", "shuffle", "lda1")


def heads(groups: list[np.ndarray], width: int = WIDTH) -> dict[str, CompactHead]:
    """Use the same two LFW shot groups for the graph and all learned controls."""
    if [g.shape[1] for g in groups] != [3, 4]:
        raise ValueError("Expected LFW groups with three and four images per owner")
    fitted = fit(groups, width=width)
    models = {
        name: fitted[name] for name in ("graph", "pca", "wccn", "shuffle", "full")
    }
    unreduced = fit(groups, width=groups[0].shape[-1])
    models["full_wccn"] = unreduced["wccn"]
    models["full_shuffle"] = unreduced["shuffle"]
    # Use the original SINGLE raw and LDA1 implementations, including float32.
    for name, matrix, offset in references(groups, width):
        if name in ("raw", "lda1"):
            models[name] = CompactHead(matrix, offset)
    return models


def verify(
    z: np.ndarray, models: dict[str, CompactHead], *, reps: int = DRAWS
) -> tuple[list[dict], list[dict]]:
    """Calibrate on the first third. Pair owner draws on the last third only."""
    cal, dev, check = np.split(z, 3)
    rows, samples = [], {}
    for name, head in models.items():
        calibration = scores(head.encode(cal))
        for split, data, draws in (("development", dev, 0), ("check", check, reps)):
            test = scores(head.encode(data))
            stats, bootstrap = evaluate(calibration, test, reps=draws)
            rows.append(
                {
                    "split": split,
                    "method": name,
                    "width": head.matrix.shape[1],
                    **stats,
                }
            )
            if split == "check":
                samples[name] = bootstrap
    differences = [
        {
            "split": "check",
            "lhs": target,
            "rhs": control,
            "draws": reps,
            **contrasts(samples, (target,), (control,)),
        }
        for target, controls in (
            ("graph", (*CONTROLS, "full")),
            ("full", ("raw", "full_wccn", "full_shuffle")),
        )
        for control in controls
    ]
    return rows, differences


def run(lfw: Path, cfp: Path, out: Path) -> None:
    train = training(lfw)
    panels = load(cfp)
    points, differences = [], []
    for encoder in ("cnn", "vit"):
        groups = train[encoder][2:]
        info = {
            "encoder": encoder,
            "train_owners": sum(len(g) for g in groups),
            "train_images": sum(len(g) * g.shape[1] for g in groups),
            "k": WIDTH,
        }
        rows, deltas = verify(panels[encoder].z, heads(groups))
        points.extend({**info, **row} for row in rows)
        differences.extend({**info, **row} for row in deltas)
    write(out / "scores.csv", points)
    write(out / "contrasts.csv", differences)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for flag in ("lfw", "cfp", "out"):
        parser.add_argument("--" + flag, required=True, type=Path)
    args = parser.parse_args()
    run(args.lfw, args.cfp, args.out)
