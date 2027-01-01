"""Fit one raw ViT-to-CNN isometry on all paired LFW rows and evaluate CFP.

The squared-norm diagnostic is an unbounded dot product, not a cosine. All
thresholds use calibration, all paired resampling uses check owners only.
"""

import argparse
from pathlib import Path

import numpy as np

from ..reviews.teacher_study.analysis import cluster_ci, compact_eval
from ..reviews.teacher_study.analysis.cfp import unit
from . import metric_cfp, quality_alignment, quality_cfp

REFERENCE = "score_mean"
DIAGNOSTIC = "aligned_sqnorm_dot"


def _rotation(groups):
    """Use every slot once, including singletons and owners with two photos."""
    left, right = groups["cnn"], groups["vit"]
    if (
        not left
        or len(left) != len(right)
        or any(x.shape != y.shape for x, y in zip(left, right, strict=True))
    ):
        raise ValueError("Expected corresponding LFW rows")
    width = left[0].shape[-1]
    rows = [
        np.concatenate([x.reshape(-1, 1, width) for x in group])
        for group in (left, right)
    ]
    return quality_alignment.fit(rows)[1], len(rows[0])


def _scores(cnn, vit, rotation):
    if cnn.shape != vit.shape or cnn.ndim != 3 or cnn.shape[1] != 14:
        raise ValueError("Expected paired CFP inputs with 14 views")
    x, y = unit(cnn), unit(vit)
    a, b = compact_eval.scores(x), compact_eval.scores(y)
    mean = (x + y @ rotation) / 2
    cosine = compact_eval.scores(unit(mean))
    # Scale each image independently, including both query and reference.
    scaled = mean / np.sum(mean**2, axis=2, keepdims=True)
    p = scaled[:, 10:].transpose(1, 0, 2)
    f = scaled[:, :10].transpose(1, 2, 0)
    return {
        "cnn": a,
        "vit": b,
        REFERENCE: (a + b) / 2,
        "aligned": cosine,
        DIAGNOSTIC: (p[:, None] @ f).reshape(cosine.shape),
    }


def _transfer(scores, stats, weights):
    """Paired TAR/FMR draws with the calibration thresholds held fixed."""
    slots, n, _ = scores.shape
    total = slots * (n**2 - (weights**2).sum(1))
    positive = scores.diagonal(axis1=1, axis2=2)
    draws = {}
    for d in quality_cfp.DENOMINATORS:
        cut = stats[f"threshold_{d}"]
        tp = weights @ (positive > cut).sum(0)
        fa, _ = cluster_ci._fixed(scores, weights, cut, None)
        draws[f"fixed_tar_{d}"] = tp / (slots * n)
        draws[f"fixed_fmr_{d}"] = fa / total
    return draws


def _intervals(left, right):
    result = {}
    for key, values in left.items():
        delta = values - right[key]
        low, high = np.quantile(delta[1:], [0.025, 0.975])
        result.update(
            {f"{key}_delta": delta[0], f"{key}_low": low, f"{key}_high": high}
        )
    return result


def verify(groups, panels, *, reps=metric_cfp.DRAWS):
    rotation, count = _rotation(groups)
    x, y = (panels[name] for name in ("cnn", "vit"))
    if x.z.shape != y.z.shape or not np.array_equal(x.yaw, y.yaw):
        raise ValueError("Mismatched CFP row metadata")
    cal_x, _, check_x = np.split(x.z, 3)
    cal_y, _, check_y = np.split(y.z, 3)
    cal = _scores(cal_x, cal_y, rotation)
    check = _scores(check_x, check_y, rotation)
    weights, _ = cluster_ci._owner_weights(len(check_x), reps, 7513)
    rows, samples, fixed, decisions = [], {}, {}, {}
    for name, scores in check.items():
        stats, samples[name] = compact_eval.evaluate(cal[name], scores, reps=reps)
        decisions[name] = quality_cfp._audit(scores, stats)
        fixed[name] = _transfer(scores, stats, weights)
        rows.append(
            {
                "split": "check",
                "method": name,
                "lfw_rows": count,
                "width": x.z.shape[-1] * (2 if name == REFERENCE else 1),
                **stats,
            }
        )
    contrasts = [
        {
            "split": "check",
            "lhs": name,
            "rhs": REFERENCE,
            "draws": reps,
            **compact_eval.contrasts(samples, (name,), (REFERENCE,)),
            **_intervals(fixed[name], fixed[REFERENCE]),
            **quality_cfp._changes(decisions[name], decisions[REFERENCE]),
        }
        for name in check
        if name != REFERENCE
    ]
    return rows, contrasts


def run(lfw: Path, cfp: Path, out: Path):
    # Both caches use a single shared label/slot key per row. The standard
    # loaders validate joint rosters and apply identical row permutations.
    for path in sorted(cfp.glob("block-*.npz")):
        with np.load(path, allow_pickle=False) as block:
            shape = block["labels"].shape
            if (
                len(shape) != 1
                or block["slots"].shape != shape
                or any(block[k].shape != (*shape, 512) for k in ("cnn", "vit"))
            ):
                raise ValueError("Mismatched CFP block")
    rows, contrasts = verify(metric_cfp.training(lfw), metric_cfp.load(cfp))
    metric_cfp.write(out / "scores.csv", rows)
    metric_cfp.write(out / "contrasts.csv", contrasts)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for flag in ("lfw", "cfp", "out"):
        parser.add_argument("--" + flag, required=True, type=Path)
    run(**vars(parser.parse_args()))
