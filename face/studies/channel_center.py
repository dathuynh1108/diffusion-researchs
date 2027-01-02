"""Post hoc identity and centering diagnostics for the two locked channel heads.

Only the single-image contrasts are admissible for verification. The remaining
rows deliberately use owner groups to audit label sharing or extra images.
"""

import argparse
from collections import defaultdict
from pathlib import Path

import numpy as np

from . import camera_scores, image_train, metric_study
from . import channel_transfer as ct
from .channel_conditions import REPORT, row, verify
from .quality_alignment import _unit


def _scores(x):
    return ct.pairs(_unit(x), np.ones((5, 5), dtype=bool))


def _groups(a, b):
    """Split all eight unused slots into two disjoint, side-balanced sets."""
    return tuple(
        [(a + i) % 5 for i in offsets] + [5 + (b + i) % 5 for i in offsets]
        for offsets in ((1, 2), (3, 4))
    )


def supported_scores(residual, prediction):
    """Two support assignments. Each side uses only its own person's images."""
    if (
        residual.shape != prediction.shape
        or residual.ndim != 3
        or residual.shape[1] != 10
    ):
        raise ValueError("Expected aligned arrays of ten views per owner")
    n = len(residual)
    scores = np.empty((2, 2, n, n, 25))
    for a, b in np.ndindex(5, 5):
        left, right = _groups(a, b)
        for order, (i, j) in enumerate(((left, right), (right, left))):
            # Control: pool the same five residuals with equal image weights.
            for mode, (extra, scale) in enumerate(((prediction, 1), (residual, 4))):
                x = _unit(residual[:, a] + scale * extra[:, i].mean(1))
                y = _unit(residual[:, 5 + b] + scale * extra[:, j].mean(1))
                scores[mode, order, :, :, 5 * a + b] = x @ y.T
    return scores.clip(-1, 1)


def _area(scores, weights):
    # Only rank-based log-TAR is used. The cutoff is immaterial here.
    return camera_scores._stratum(scores, weights, np.ones(len(weights)))["log_tar"]


def _controls(residual, prediction, p_scores):
    """Identical draws across encoder seeds. Permute whole owners, never images."""
    n = len(residual)
    rng = np.random.default_rng(8111)
    random_pair = [ct.calibrate(p_scores[:, rng.permutation(n)])[0] for _ in range(199)]
    # Deliberately give every image of a person the same *wrong* center.
    # Each assignment is one random cycle, so nobody receives their own center.
    center = prediction.mean(1, keepdims=True)
    wrong = []
    for _ in range(32):
        ix = rng.permutation(n)
        donor = np.empty_like(ix)
        donor[ix] = np.roll(ix, 1)
        wrong.append(ct.calibrate(_scores(residual + center[donor]))[0])
    return {"random_pair": random_pair, "wrong_shared": wrong}


def evaluate(runs, panel, seed, weights):
    audit = row(REPORT / "layers/audit.csv", panel=panel, seed=seed)
    if audit["features"] != image_train.sha(
        runs / f"quality/layers/{panel}-{seed}.npz"
    ):
        raise ValueError("Different layer cache")
    z, u = ct.features(runs, panel, seed)
    train, _, test = ct.split(panel)
    keep = ct.layout(panel, None)[0]
    m, c = (ct.fit(z[train][:, :, keep], u[train][:, :, keep], k) for k in ct.PRIMARY)
    base, head = (
        row(REPORT / panel / "points.csv", held="all", seed=seed, method=k)
        for k in ct.PRIMARY
    )
    lm, lc = int(base["strength"]), int(head["strength"])
    wm, wc = m.matrix(lm), c.matrix(lc)
    x = z[test, 0] - c.mu_z
    p = (u[test, 0] - c.mu_u) @ c.B
    r = x - p
    # Freeze the entire whitening matrix, not just its scalar strength.
    values = {
        "matched": x @ wm,
        "subtract_fixed_matched": r @ wm,
        "no_subtract_fixed_channel": x @ wc,
        "channel": r @ wc,
        "prediction": p,
        "shared_oracle": (r + p.mean(1, keepdims=True)) @ wc,
    }
    if lm != lc:
        values["channel_at_matched_strength"] = r @ c.matrix(lm)
        values["matched_at_channel_strength"] = x @ m.matrix(lc)
    draws = {name: _area(_scores(y), weights) for name, y in values.items()}
    for name, expected in zip(ct.PRIMARY, (base, head), strict=True):
        verify(expected, {"log_tar": draws[name][0]})
    # Pool statistics over the two assignments, never their scores or vectors.
    supported = supported_scores(values["channel"], p @ wc)
    for name, assignments in zip(
        ("disjoint_add", "disjoint_pool"), supported, strict=True
    ):
        draws[name] = np.mean([_area(s, weights) for s in assignments], axis=0)
    controls = _controls(values["channel"], p @ wc, _scores(p))
    return draws, controls


def _summary(samples):
    avg = np.mean(samples, axis=0)
    lo, hi = np.quantile(avg[1:], [0.025, 0.975])
    return {"log_tar": avg[0], "low": lo, "high": hi}


def _contrasts(panel):
    yield "channel", "matched"
    yield "subtract_fixed_matched", "matched"
    yield "channel", "subtract_fixed_matched"
    yield "channel", "no_subtract_fixed_channel"
    yield "shared_oracle", "channel"
    yield "disjoint_add", "channel"
    yield "disjoint_add", "disjoint_pool"
    if panel == "fei":
        yield "channel_at_matched_strength", "matched"
        yield "channel", "matched_at_channel_strength"


def run(runs, out):
    if out.exists():
        raise FileExistsError(out)
    points, scores, effects, controls = [], [], [], []
    for panel in ("muct", "fei"):
        _, val, test = ct.split(panel)
        w = camera_scores._draws(len(val), len(test), 2000, 8103, 5)[1]
        samples, nulls = defaultdict(list), defaultdict(list)
        for seed in image_train.SEEDS:
            draws, checks = evaluate(runs, panel, seed, w)
            for name, values in draws.items():
                samples[name].append(values)
                points.append(
                    {"panel": panel, "seed": seed, "method": name, "log_tar": values[0]}
                )
            for name, values in checks.items():
                nulls[name].append(values)
            print(panel, seed, flush=True)
        for name, values in samples.items():
            scores.append(dict(panel=panel, method=name, **_summary(values)))
        for lhs, rhs in _contrasts(panel):
            delta = np.subtract(samples[lhs], samples[rhs])
            effects.append(
                dict(
                    panel=panel,
                    lhs=lhs,
                    rhs=rhs,
                    wins=int((delta[:, 0] > 0).sum()),
                    **_summary(delta),
                )
            )
        for name, values in nulls.items():
            means = np.mean(values, axis=0)
            controls.append(
                {
                    "panel": panel,
                    "method": name,
                    "repeats": len(means),
                    "mean": means.mean(),
                    "minimum": means.min(),
                    "maximum": means.max(),
                }
            )
    out.mkdir(parents=True)
    for name, table in (
        ("points", points),
        ("scores", scores),
        ("effects", effects),
        ("controls", controls),
    ):
        metric_study._save(out / f"{name}.csv", table)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--runs", type=Path, default=Path("runs"))
    parser.add_argument("--out", type=Path, required=True)
    run(**vars(parser.parse_args()))
