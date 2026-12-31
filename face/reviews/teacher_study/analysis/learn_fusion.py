"""Post hoc supervised fusion of three enrollment images against one profile.

Locked before replay. Separately for each frozen encoder and each 3F/FPP
gallery, use only owners 0:100 to learn a monotone pairwise logistic ranker.
Each genuine pair competes with the nearest three wrong enrollments and the
nearest three wrong probes by unweighted centroid cosine, within its draw.
There are 9,600 differences but only 100 training identities. This loss
learns a ranking, not posterior probabilities or an FMR guarantee.

Primary contrast at transferred 1e-4: learn_yaw_profile vs learn_yaw_front
and add_front on the same probes. Diagnostics include the unsigned-angle
ablation, the no-angle ranker, equal and fixed weights, ROC and 1e-3.
The next 204 owners only provide thresholds. The last 170 supply the test.
No tuning, score export, encoder updates or test-time cohort statistics.
"""

import numpy as np

from .benchmark import cutoff, rates
from .cfp import unit

_BASE = ("centroid", "anchor", "low", "high", "anchor_agree", "pair_agree")
_ANGLES = ("yaw_pool", "gap")
_FEATURES = _BASE + _ANGLES
_MONOTONE = {"centroid", "anchor", "low", "high", "yaw_pool"}
_MODES = ("learn", "learn_abs", "learn_yaw")


def _coordinates(data, gallery):
    """Match transfer.extra. Axes are anchor, probe slot, row, column."""
    if gallery not in ("front", "profile"):
        raise ValueError("Unknown gallery")
    first = [8] * 4 if gallery == "front" else [10, 10, 12, 12]

    def split(v):
        return (
            v[:, :4].swapaxes(0, 1)[:, None],
            v[:, first].swapaxes(0, 1)[None],
            v[:, np.add(first, 1)].swapaxes(0, 1)[None],
            v[:, [12, 13, 10, 11]].swapaxes(0, 1)[None],
        )

    x, a, b, q = split(data.z)
    tx, ta, tb, tq = split(data.yaw)

    def dot(z):
        return q @ z.swapaxes(-1, -2)

    sx, sa, sb = dot(x), dot(a), dot(b)
    total = a + b
    centroid = dot(unit(x + total))
    base = {
        "centroid": centroid,
        "anchor": sx,
        "low": np.minimum(sa, sb),
        "high": np.maximum(sa, sb),
        "anchor_agree": (x * total).sum(-1)[..., None, :] / 2,
        "pair_agree": (a * b).sum(-1)[..., None, :],
    }

    def angles(transform):
        probe = transform(tq)[..., :, None]
        gaps = [np.abs(probe - transform(t)[..., None, :]) for t in (tx, ta, tb)]
        nearest = np.minimum(np.minimum(gaps[0], gaps[1]), gaps[2])
        w = [np.exp((nearest**2 - g**2) / (2 * 30**2)) for g in gaps]
        pooled = (w[0] * sx + w[1] * sa + w[2] * sb) / sum(w)
        return {"yaw_pool": pooled, "gap": nearest / 90}

    signed = angles(np.asarray)
    simple = {"add_" + gallery: centroid, "yaw_" + gallery: signed["yaw_pool"]}
    if gallery == "profile":
        simple["weighted"] = dot(unit(x + total / 2))
    # Use fixed units, independent of calibration and evaluation statistics.
    base = {k: 10 * np.broadcast_to(v, centroid.shape) for k, v in base.items()}
    modes = {"learn": base}
    for name, extra in (("learn_abs", angles(np.abs)), ("learn_yaw", signed)):
        modes[name] = base | {"yaw_pool": 10 * extra["yaw_pool"], "gap": extra["gap"]}
    return simple, modes


def _differences(features):
    """Subtract each row and column rival from the corresponding genuine pair."""
    s = features["centroid"]
    n = s.shape[-1]
    if n < 4:
        raise ValueError("Need three different competitors per owner")
    off = np.where(np.eye(n, dtype=bool), -np.inf, s)
    row = np.argpartition(off, -3, axis=-1)[..., -3:]
    col = np.argpartition(off.swapaxes(-2, -1), -3, axis=-1)[..., -3:]

    def subtract(v):
        same = np.diagonal(v, axis1=-2, axis2=-1)[..., None]
        return np.concatenate(
            [
                (same - np.take_along_axis(v, row, -1)).ravel(),
                (same - np.take_along_axis(v.swapaxes(-2, -1), col, -1)).ravel(),
            ]
        )

    return np.column_stack([subtract(v) for v in features.values()])


def _fit(features):
    """Minimize mean softplus(-D w) + 0.01 ||w||²/2 by projected FISTA."""
    d = _differences(features)
    reg = 0.01
    bound = reg + np.linalg.eigvalsh(d.T @ d)[-1] / (4 * len(d))
    positive = np.array([name in _MONOTONE for name in features])
    current = y = np.zeros(d.shape[1])
    for i in range(1, 401):
        probability = 1 / (1 + np.exp(np.clip(d @ y, -60, 60)))
        grad = reg * y - d.T @ probability / len(d)
        updated = y - grad / bound
        updated[positive] = updated[positive].clip(min=0)
        y = updated + (i - 1) / (i + 2) * (updated - current)
        current = updated
    return dict(zip(features, current.tolist(), strict=True))


def _scores(data, gallery, weights):
    scores, modes = _coordinates(data, gallery)
    for mode in _MODES:
        beta = weights[mode + "_" + gallery]
        scores[mode + "_" + gallery] = sum(beta[k] * x for k, x in modes[mode].items())
    return scores


def _rows(encoder, cal, test, weights):
    same = np.eye(170, dtype=bool)
    for rule, source in (("transfer", cal), ("roc", test)):
        for den in (10000, 1000):
            hits = {k: s > cutoff(source[k], den) for k, s in test.items()}
            base = hits["add_front"]
            learned = hits["learn_yaw_front"]
            for key, hit in hits.items():
                beta = weights.get(key, {})
                yield dict(
                    encoder=encoder,
                    case="extra",
                    rule=rule,
                    denom=den,
                    method=key,
                    reference="add_front",
                    threshold=cutoff(source[key], den),
                    **rates(hit, np.diagonal(base, axis1=-2, axis2=-1)),
                    new_fa=int((hit & ~base & ~same).sum()),
                    removed_fa=int((~hit & base & ~same).sum()),
                    gain_vs_learn_front=int((hit & ~learned & same).sum()),
                    loss_vs_learn_front=int((~hit & learned & same).sum()),
                    new_fa_vs_learn_front=int((hit & ~learned & ~same).sum()),
                    removed_fa_vs_learn_front=int((~hit & learned & ~same).sum()),
                    **{"coef_" + k: beta.get(k) for k in _FEATURES},
                )


def run(panel):
    """Return aggregate rows for analysis.benchmark.write."""
    rows = []
    for encoder, data in panel.items():
        if data.z.shape[:2] != (474, 14) or data.yaw.shape != (474, 14):
            raise ValueError("Expected 474 owners with 14 slots and angles")
        if not np.isfinite(data.yaw).all():
            raise ValueError("Nonfinite angles")
        cal, test, weights = {}, {}, {}
        for gallery in ("front", "profile"):
            _, fit = _coordinates(data[:100], gallery)
            for mode, features in fit.items():
                weights[mode + "_" + gallery] = _fit(features)
            cal.update(_scores(data[100:304], gallery, weights))
            test.update(_scores(data[304:], gallery, weights))
        rows.extend(_rows(encoder, cal, test, weights))
    return rows
