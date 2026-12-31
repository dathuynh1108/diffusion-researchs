"""Exploratory CFP signed-change controls on the original paired template draws."""

import argparse
from collections import defaultdict
from pathlib import Path

import numpy as np

from .connectivity_eval import _write
from .motion_proxy import cfp
from .pose_data import SEED, features, load
from .pose_repeat import sample
from .pose_templates import unit
from .pose_turn import stats


def rosters(groups, draw):
    """Each array has dimensions person, side, photo within side."""
    people = [p for fold in sample(groups, SEED + draw) for p in fold]
    f = np.stack([x[:4] for x, _ in people])
    p = np.stack([x[:2] for _, x in people])
    return {
        "FP": np.stack((f[:, :2], p), axis=-1),
        "FF": np.stack((f[:, :2], f[:, 2:]), axis=-1),
    }


def orders(ids, detector, random, role):
    """Order high confidence first, or less absolute nose displacement first."""
    shape = ids.shape[:2]
    if role == "FP":
        yield "frontal_to_profile", np.ones(shape), {}
    yield "random", random, {}
    conf, nose = detector[ids].transpose(3, 0, 1, 2)
    valid = (conf >= 0.5).all(2)
    for name, key in (("confidence", -conf), ("abs_nose", np.abs(nose))):
        delta = key[:, :, 1] - key[:, :, 0]
        usable = valid & (delta != 0)
        signs = np.where(usable, np.sign(delta), random)
        both = usable.all(1)
        alignment = {}
        if role == "FP":
            alignment = {
                "ordered_sides": int(usable.sum()),
                "profile_last": int((usable & (delta > 0)).sum()),
                "ties": int((valid & (delta == 0)).sum()),
                "missing": int((~valid).sum()),
                "ordered_people": int(both.sum()),
                "one_reversal": int((both & (signs[:, 0] != signs[:, 1])).sum()),
            }
        yield name, signs, alignment


def directions(z, ids):
    """Disjoint side A and side B means and normalized differences."""
    if len(np.unique(ids)) != ids.size:
        raise ValueError("A photo occurs more than once in this draw")
    x, y = z[ids[:, :, 0]], z[ids[:, :, 1]]
    mean, change = unit(x + y), unit(y - x)
    return mean[:, 0] @ mean[:, 1].T, change[:, 0] @ change[:, 1].T


def diagnostics(mean, change, signs):
    """Reversing a template changes the sign of its difference only."""
    signed = change * np.outer(signs[:, 0], signs[:, 1])

    def two_ways(matrix):
        return np.vstack((stats(matrix), stats(matrix.T)))

    baseline = two_ways(mean)[:, 0]
    movement = two_ways(signed)
    combined = two_ways(mean + 0.1 * signed)[:, 0]
    return {
        "decisions": len(baseline),
        "mean_rank1": float(baseline.mean()),
        "difference_rank1": float(movement[:, 0].mean()),
        "same_dot": float(movement[:, 1].mean()),
        "other_dot": float(movement[:, 2].mean()),
        "combined_rank1": float(combined.mean()),
        "gained": int((combined > baseline).sum()),
        "lost": int((combined < baseline).sum()),
    }


def summarize(rows):
    grouped = defaultdict(list)
    for r in rows:
        grouped[r["model"], r["roster"], r["order"]].append(r)
    rates = (
        "mean_rank1",
        "difference_rank1",
        "same_dot",
        "other_dot",
        "combined_rank1",
    )
    for (model, roster, order), group in grouped.items():
        counts = ("decisions", "gained", "lost")
        yield {
            "model": model,
            "roster": roster,
            "order": order,
            "draws": len(group),
            **{k: sum(r[k] for r in group) for k in counts},
            **{k: float(np.mean([r[k] for r in group])) for k in rates},
            "draw_wins": sum(r["combined_rank1"] > r["mean_rank1"] for r in group),
            "draw_losses": sum(r["combined_rank1"] < r["mean_rank1"] for r in group),
        }


def run(output):
    files = ("draws.csv", "summary.csv", "ordering.csv")
    if any((output / name).exists() for name in files):
        raise FileExistsError(output)
    info, _, _, groups = load()
    detector, _ = cfp()
    models = {k: unit(features(k, info).astype(np.float64)) for k in ("MBF", "A0_frozen")}
    rows, checks = [], []
    for draw in range(1, 21):
        signs = np.random.default_rng(SEED + 1000 + draw).choice([-1, 1], size=(447, 2))
        for roster, ids in rosters(groups, draw).items():
            matrices = {k: directions(z, ids) for k, z in models.items()}
            for order, chosen, counts in orders(ids, detector, signs, roster):
                if counts:
                    checks.append({"draw": draw, "order": order, **counts})
                for model, (mean, change) in matrices.items():
                    rows.append(
                        {
                            "model": model,
                            "draw": draw,
                            "roster": roster,
                            "order": order,
                            **diagnostics(mean, change, chosen),
                        }
                    )
    output.mkdir(exist_ok=True, parents=True)
    for name, records in zip(files, (rows, list(summarize(rows)), checks), strict=True):
        _write(output / name, records)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=Path("face/reviews/motion/placebo"))
    run(**vars(parser.parse_args()))
