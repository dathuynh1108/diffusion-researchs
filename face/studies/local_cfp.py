"""Two-photo CFP enrollment with a held-out individual probe and frozen encoders."""

import argparse
from collections import defaultdict
from pathlib import Path

import numpy as np

from .connectivity_eval import _write
from .motion_proxy import cfp
from .pose_data import SEED, features, load
from .pose_repeat import sample
from .pose_templates import unit
from .score import require

LIMIT = 7 / 3
PENALTY = 4 * 2
DENOMINATORS = (1000, 10000)


def roster(groups, draw):
    """Reserve both probes in advance, even for the larger pooling control."""
    subjects = [pair for group in sample(groups, SEED + draw) for pair in group]
    probes = np.array([[f[0], p[0]] for f, p in subjects])
    enrolled = [np.r_[f[1:], p[1:]] for f, p in subjects]
    refs = np.array([[f[1], p[1]] for f, p in subjects])
    same_role = np.array([[f[1:3], p[1:3]] for f, p in subjects])
    all_images = np.concatenate([probes.ravel(), *enrolled])
    require(len(np.unique(all_images)) == len(all_images), "Repeated image across roles")
    return probes, refs, enrolled, same_role


def coefficient(probes, refs, mode):
    """Closed form for two centered observations, multiplying (P - F)/2."""

    def design(x):
        if mode == "confidence":
            return np.clip((x[..., :1] - 0.8) / 0.1, -LIMIT, LIMIT)
        p = np.clip(x[..., 1] / 0.30, -LIMIT, LIMIT)
        if mode == "magnitude":
            return abs(p)[..., None]
        require(mode == "ridge", "Unknown descriptor")
        return np.stack((p, abs(p)), axis=-1)

    valid = (probes[:, 0] >= 0.5)[:, None] & (refs[..., 0] >= 0.5).all(1)[None, :]
    h = design(refs)
    delta = h[:, 1] - h[:, 0]
    numer = design(probes) @ delta.T - (h.mean(1) * delta).sum(1)
    return np.where(valid, numer / (PENALTY + 0.5 * (delta**2).sum(1)), 0.0)


def matrices(q, refs, pooled, qmeta, rmeta, role):
    """Every row competes against the same people. Only oracle controls know roles."""
    require(role in ("frontal", "profile"), "Invalid probe role")
    sign = 1 if role == "profile" else -1
    f, p = refs[:, 0], refs[:, 1]
    a, b = q @ f.T, q @ p.T
    base, change = (a + b) / 2, (b - a) / 2
    cosine = (f * p).sum(1)

    def predict(weight):
        # The half-sum and half-difference of two unit vectors are orthogonal.
        norm = np.sqrt(((1 + cosine) + weight**2 * (1 - cosine)) / 2)
        require((norm > 1e-10).all(), "Undefined prediction")
        return (base + weight * change) / norm

    t = coefficient(qmeta, rmeta, "ridge")
    return {
        "frontal_only": a,
        "profile_only": b,
        "mean": predict(0),
        "ridge": predict(t),
        "magnitude": predict(coefficient(qmeta, rmeta, "magnitude")),
        "reversed": predict(-t),
        "confidence": predict(coefficient(qmeta, rmeta, "confidence")),
        "role_60": predict(sign * 0.2),
        "role_matched": predict(sign * abs(t)),
        "all_enrolled": q @ pooled.T,
    }


def boundary(negative, budget):
    """Accept strictly above the first excluded score, including all tie checks."""
    require(0 <= budget < len(negative), "Invalid false-accept budget")
    return -np.partition(-negative, budget)[budget]


def decisions(matrix, first, denominator):
    """Full descriptive ROC plus disjoint, two-way person calibration."""
    n = len(matrix)
    require(matrix.shape == (n, n) and np.isfinite(matrix).all(), "Invalid scores")
    require(1 < first < n - 1, "Empty calibration or evaluation group")
    neg = matrix[~np.eye(n, dtype=bool)]
    budget = len(neg) // denominator
    cutoff = boundary(neg, budget)
    require(int((neg > cutoff).sum()) == budget, "ROC boundary tie prevents matched FAR")
    full = matrix.diagonal() > cutoff
    best = matrix == matrix.max(axis=1, keepdims=True)
    rank1 = float((best.diagonal() / best.sum(axis=1)).mean())
    groups = (matrix[:first, :first], matrix[first:, first:])
    negatives = [x[~np.eye(len(x), dtype=bool)] for x in groups]
    crossfit, cross_fa, thresholds = [], 0, []
    for i, block in enumerate(groups):
        train = negatives[1 - i]
        cut = boundary(train, len(train) // denominator)
        thresholds.append(float(np.nextafter(cut, np.inf)))
        crossfit.append(block.diagonal() > cut)
        cross_fa += int((negatives[i] > cut).sum())
    return (
        full,
        np.concatenate(crossfit),
        {
            "rank1": rank1,
            "genuine": n,
            "roc_impostors": len(neg),
            "roc_fa": budget,
            "cross_impostors": sum(map(len, negatives)),
            "cross_fa": cross_fa,
            "threshold_test_first": thresholds[0],
            "threshold_test_second": thresholds[1],
        },
    )


def compare(scores, first, denominator):
    reference = decisions(scores["mean"], first, denominator)
    for method, matrix in scores.items():
        full, held, counts = decisions(matrix, first, denominator)
        row = {"method": method, "target_far": 1 / denominator, **counts}
        for key, accepted, prior in (
            ("roc", full, reference[0]),
            ("cross", held, reference[1]),
        ):
            row[key + "_ta"] = int(accepted.sum())
            row[key + "_fixed"] = int((accepted & ~prior).sum())
            row[key + "_lost"] = int((~accepted & prior).sum())
        yield row


def summarize(rows):
    groups = defaultdict(list)
    for r in rows:
        groups[r["model"], r["probe"], r["target_far"], r["method"]].append(r)
    for (name, probe, target, method), parts in groups.items():
        require([x["draw"] for x in parts] == list(range(1, 21)), "Incomplete draws")
        summary = {
            "model": name,
            "probe": probe,
            "target_far": target,
            "method": method,
            "rank1": float(np.mean([r["rank1"] for r in parts])),
        }

        def total(field, parts=parts):
            return sum(x[field] for x in parts)

        for key in ("roc", "cross"):
            summary[key + "_tar"] = total(key + "_ta") / total("genuine")
            summary[key + "_far"] = total(key + "_fa") / total(key + "_impostors")
            for suffix in ("fixed", "lost"):
                summary[key + "_" + suffix] = total(key + "_" + suffix)
            net = np.array([r[key + "_fixed"] - r[key + "_lost"] for r in parts])
            summary[key + "_wins"] = int((net > 0).sum())
            summary[key + "_losses"] = int((net < 0).sum())
        yield summary


def run(output):
    if any((output / name).exists() for name in ("draws.csv", "summary.csv", "coverage.csv")):
        raise FileExistsError(output)
    info, _, _, groups = load()
    meta = cfp()[0].astype(np.float64)
    first = sum(map(len, groups[:5]))
    require(first == 215 and sum(map(len, groups)) == 447, "Changed component split")
    models = {k: unit(features(k, info).astype(np.float64)) for k in ("MBF", "A0_frozen")}
    rows, coverage = [], []
    for draw in range(1, 21):
        probes, refs, enrolled, same_role = roster(groups, draw)
        for column, role in enumerate(("frontal", "profile")):
            probe = probes[:, column]
            valid_q = meta[probe, 0] >= 0.5
            valid_ref = (meta[refs, 0] >= 0.5).all(1)
            coverage.append(
                {
                    "draw": draw,
                    "probe": role,
                    "people": len(probe),
                    "valid_probe": int(valid_q.sum()),
                    "valid_enrollment": int(valid_ref.sum()),
                    "valid_genuine": int((valid_q & valid_ref).sum()),
                    "enrolled_images": sum(map(len, enrolled)),
                }
            )
            for name, z in models.items():
                pooled = unit(np.stack([z[ids].mean(0) for ids in enrolled]))
                scores = matrices(z[probe], z[refs], pooled, meta[probe], meta[refs], role)
                # Post-hoc equal-size controls each replace one of the two enrolled photos.
                for i, key in enumerate(("two_frontal", "two_profile")):
                    scores[key] = z[probe] @ unit(z[same_role[:, i]].mean(1)).T
                for target in DENOMINATORS:
                    rows.extend(
                        {"draw": draw, "model": name, "probe": role, **row}
                        for row in compare(scores, first, target)
                    )
        print(f"Scored CFP draws {draw}/20", flush=True)
    summary = list(summarize(rows))
    output.mkdir(exist_ok=True, parents=True)
    _write(output / "draws.csv", rows)
    _write(output / "summary.csv", summary)
    _write(output / "coverage.csv", coverage)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=Path("face/reviews/local/cfp"))
    run(**vars(parser.parse_args()))
