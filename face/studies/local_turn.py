"""Pointing'04 cross-series geometric response at held-out nominal pan angles."""

import argparse
from pathlib import Path

import numpy as np
import torch

from . import pose_turn
from .connectivity_eval import _write
from .motion_predict import donors
from .pose_templates import unit
from .score import require

ENROLL = np.array([-60, -30, 0, 30, 60])
QUERIES = (-90, -75, -45, -15, 15, 45, 75, 90)
METRICS = ("rank1", "genuine", "hardest", "margin", "matched_tar")
SEED = 9281


def design(x):
    """Two centered orthogonal columns on the five enrollment positions."""
    return np.stack((x, np.abs(x) - np.mean(abs(ENROLL / 60))), axis=-1)


def fit(enrollment):
    """Fit each person's signed and absolute response in ambient coordinates."""
    n = len(enrollment)
    require(n > 2 and enrollment.shape[1] == len(ENROLL), "Expected five enrollment views")
    center = enrollment.mean(axis=1)
    coefficients = np.linalg.pinv(design(ENROLL / 60)) @ (enrollment - center[:, None])
    others = (coefficients.sum(axis=0) - coefficients) / (n - 1)
    return center, coefficients, others


def matched_residual(base, own, donor):
    """Preserve radial part and tangent norm, replacing only tangent direction."""
    pole = unit(base)
    radial = (own * pole).sum(axis=-1, keepdims=True) * pole
    tangent = donor - (donor * pole).sum(axis=-1, keepdims=True) * pole
    length = np.linalg.norm(own - radial, axis=-1, keepdims=True)
    return radial + length * unit(tangent)


def interpolate(enrollment, angle, wide=False):
    """Interpolate in the enclosing interval, clamping beyond the endpoints."""
    x = np.clip(angle, ENROLL[0], ENROLL[-1])
    right = 4 if wide else np.clip(np.searchsorted(ENROLL, x), 1, 4)
    left = 0 if wide else right - 1
    t = (x - ENROLL[left]) / (ENROLL[right] - ENROLL[left])
    return unit((1 - t) * enrollment[:, left] + t * enrollment[:, right])


def templates(enrollment, angle, other_frontal):
    """No probe image enters this function. Only the placebo uses a second capture."""
    center, slopes, others = fit(enrollment)
    x = angle / 60
    shared = design(x) @ others
    base = center + shared
    motion = design(x) @ slopes
    own = motion - shared
    delta = slopes - others
    reverse = design(-x) @ delta
    result = {
        "mean": unit(center),
        "local": interpolate(enrollment, angle),
        "wide": interpolate(enrollment, angle, wide=True),
        "shared": unit(base),
        "personal": unit(base + own),
        "personal_clipped": unit(center + design(np.clip(x, -1, 1)) @ slopes),
        "signed_only": unit(base + x * delta[:, 0]),
        "absolute_only": unit(base + design(x)[1] * delta[:, 1]),
        "reversed_pan": unit(center + design(-x) @ slopes),
        "reversed_residual": unit(base + matched_residual(base, own, reverse)),
    }
    # Subtract the recipient's other-person mean. Up to positive row scaling,
    # this gives donor minus the mean excluding both donor and recipient.
    wrong = np.stack([motion[ids] - shared for ids in donors(len(motion))])
    same_angle = other_frontal - enrollment[:, 2]
    for name, direction in (
        ("wrong_person", wrong),
        ("same_angle", np.stack([same_angle, -same_angle])),
    ):
        result[name] = unit(base + matched_residual(base, own, direction))
    return result


def cases(z):
    require(z.shape[:3] == (15, 2, 13), "Expected two complete series for 15 people")
    select = (ENROLL + 90) // 15
    for s in (0, 1):
        enrollment = z[:, s][:, select]
        for angle in QUERIES:
            query = z[:, 1 - s, (angle + 90) // 15]
            galleries = templates(enrollment, angle, z[:, 1 - s, 6])
            matrices = {
                name: (query @ g.swapaxes(-1, -2)).reshape(-1, len(z), len(z))
                for name, g in galleries.items()
            }
            yield s, angle, matrices


def outcomes(scores):
    """Compute decisions per roster before averaging over placebo assignments."""
    rosters, cases, n, m = scores.shape
    require(m == n and n >= 2 and np.isfinite(scores).all(), "Invalid roster")
    positive = scores.diagonal(axis1=-2, axis2=-1)
    rivals = scores[..., ~np.eye(n, dtype=bool)].reshape(rosters, cases, n, n - 1)
    hardest = rivals.max(axis=-1)
    best = scores.max(axis=-1, keepdims=True)
    credit = (positive == best[..., 0]) / (scores == best).sum(axis=-1)
    pooled = rivals.reshape(rosters, -1)
    budget = pooled.shape[1] // 100
    boundary = -np.partition(-pooled, budget, axis=-1)[:, budget]
    matched = positive > boundary[:, None, None]
    false_accepts = (pooled > boundary[:, None]).sum(axis=1)
    require((false_accepts <= budget).all(), "Exceeded matched budget")
    samples = np.stack((credit, positive, hardest, positive - hardest, matched), axis=-1)
    return samples.mean(axis=(0, 1)), false_accepts, budget


def analyze(z, model):
    trials = list(cases(z))
    groups = {
        "all": trials,
        "inside": [row for row in trials if abs(row[1]) < 60],
        "outside": [row for row in trials if abs(row[1]) > 60],
        "A_to_B": [row for row in trials if row[0] == 0],
        "B_to_A": [row for row in trials if row[0] == 1],
        **{str(t): [row for row in trials if abs(row[1]) == t] for t in (15, 45, 75, 90)},
    }
    draws = np.random.default_rng(SEED).integers(len(z), size=(10000, len(z)))
    summary, paired = [], []
    for condition, block in groups.items():
        per_person = {}
        genuine = len(block) * len(z)
        header = {"model": model, "condition": condition, "queries": genuine}
        for method in block[0][2]:
            matrices = np.stack([m[method] for _, _, m in block], axis=1)
            people, fa, budget = outcomes(matrices)
            per_person[method] = people
            summary.append(
                {
                    **header,
                    "method": method,
                    "rosters": len(fa),
                    **dict(zip(METRICS, people.mean(axis=0), strict=True)),
                    "rank1_correct": people[:, 0].sum() * len(block),
                    "matched_true_accepts": people[:, -1].sum() * len(block),
                    "impostors": genuine * (len(z) - 1),
                    "budget": budget,
                    "matched_false_accepts": fa.mean(),
                    "minimum_false_accepts": fa.min(),
                }
            )
        if condition not in ("all", "inside", "outside"):
            continue
        for method, control in per_person.items():
            if method == "personal":
                continue
            difference = per_person["personal"] - control
            lo, hi = np.quantile(difference[draws].mean(axis=1), (0.025, 0.975), axis=0)
            for j, metric in enumerate(METRICS):
                paired.append(
                    {
                        **header,
                        "control": method,
                        "metric": metric,
                        "personal_minus_control": difference[:, j].mean(),
                        "lo": lo[j],
                        "hi": hi[j],
                        "people_higher": int((difference[:, j] > 1e-12).sum()),
                        "people_lower": int((difference[:, j] < -1e-12).sum()),
                    }
                )
    return summary, paired


def run(output):
    if any((output / f).exists() for f in ("summary.csv", "paired.csv")):
        raise FileExistsError(output)
    torch.set_num_threads(2)
    images = pose_turn.crops()
    models = (
        ("MBF", pose_turn.mbf_net()[0], "cpu"),
        ("A0_frozen", pose_turn.frozen_model(), "cuda"),
    )
    summary, paired = [], []
    for model, net, device in models:
        vectors = unit(pose_turn.encode(images, net, device).astype(np.float64))
        scores, contrasts = analyze(vectors.reshape(15, 2, 13, 512), model)
        summary.extend(scores)
        paired.extend(contrasts)
    output.mkdir(parents=True, exist_ok=True)
    _write(output / "summary.csv", summary)
    _write(output / "paired.csv", paired)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=Path("face/reviews/local/turn"))
    run(**vars(parser.parse_args()))
