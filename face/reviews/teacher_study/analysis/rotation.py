"""Post hoc rotation controls. All use the original FPP cut, no new calibration."""

from itertools import combinations
from typing import NamedTuple

import numpy as np
from scipy.special import betainc

from .benchmark import cutoff
from .cfp import unit


class Turn(NamedTuple):
    front: np.ndarray
    mixed: np.ndarray
    direction: np.ndarray
    cosine: np.ndarray
    sine: np.ndarray
    pose: np.ndarray
    probes: np.ndarray
    anchor: np.ndarray


def turns(data):
    """Same 4 anchor and 2 profile draws as transfer.matrices, stacked query rows."""
    z = data.z
    for anchor in range(4):
        x = z[:, anchor]
        u = unit(x + z[:, 8:10].sum(1))
        for start, other in ((10, 12), (12, 10)):
            t = unit(x + z[:, start : start + 2].sum(1))
            c = np.clip((t * u).sum(1), -1, 1)
            tangent = t - c[:, None] * u
            pose = np.sort(data.yaw[:, start : start + 2], axis=1)
            q = z[:, other : other + 2].transpose(1, 0, 2).reshape(-1, z.shape[-1])
            yield Turn(
                u, t, unit(tangent), c, np.linalg.norm(tangent, axis=1), pose, q, x
            )


def isotropic(turn, old, cut):
    """Exact marginal acceptance for a uniform direction in the tangent space."""
    mean = old * turn.cosine
    radius = turn.sine * np.sqrt(np.maximum(1 - old**2, 0))
    t = np.divide(cut - mean, radius, out=np.zeros_like(mean), where=radius > 0)
    a = (turn.front.shape[-1] - 2) / 2
    tail = 0.5 * betainc(a, 0.5, np.maximum(1 - t**2, 0))
    return np.where(radius == 0, mean > cut, np.where(t < 0, 1 - tail, tail))


def transported(turn, fit, old):
    """Parallel transport each fit tangent on the shortest arc to each 3F pole."""
    denominator = 1 + turn.front @ fit.front.T
    if (denominator < 1e-10).any():
        raise ValueError("Parallel transport undefined at the antipode")
    weight = (turn.front @ fit.direction.T) / denominator
    shift = (turn.probes @ fit.direction.T)[:, None, :] - weight * (
        old[:, :, None] + (turn.probes @ fit.front.T)[:, None, :]
    )
    scores = (turn.cosine * old)[:, :, None] + turn.sine[:, None] * shift
    dist = ((turn.pose[:, None] - fit.pose) ** 2).sum(2)
    return scores, np.argsort(dist, axis=1, kind="stable")[:, :10]


def own_fronts(turn, unused):
    """Rotate by the original FPP angle toward each pair of unused same-owner fronts."""
    for a, b in combinations(unused.swapaxes(0, 1), 2):
        target = turn.anchor + (a + b)
        radial = (target * turn.front).sum(1, keepdims=True) * turn.front
        v = unit(target - radial)
        yield turn.cosine[:, None] * turn.front + turn.sine[:, None] * v


def thresholds(blocks):
    n = len(blocks[0].front)
    return [
        cutoff(np.stack([b.probes @ b[i].T for b in blocks]).reshape(-1, n, n), 10000)
        for i in (0, 1)
    ]


def run(panel):
    rows = []
    for encoder, data in panel.items():
        if data.z.shape != (474, 14, 512):
            raise ValueError("Expected the frozen CFP split")
        test = list(turns(data[304:]))
        cuts = {
            "transfer": thresholds(list(turns(data[100:304]))),
            "roc": thresholds(test),
        }
        totals = {}
        same = np.tile(np.eye(170, dtype=bool), (2, 1))
        for turn, fit in zip(test, turns(data[:100]), strict=True):
            old = turn.probes @ turn.front.T
            mixed = turn.probes @ turn.mixed.T
            donor, nearest = transported(turn, fit, old)
            own = np.stack(
                [turn.probes @ g.T for g in own_fronts(turn, data.z[304:, 4:8])]
            )
            for rule, (a, b) in cuts.items():
                rejected = ~same & (old <= a)
                new = rejected & (mixed > b)
                hit = donor > b
                controls = {
                    "real": mixed > b,
                    "uniform": isotropic(turn, old, b),
                    "donor": hit.mean(-1),
                    "pose10": np.take_along_axis(hit, nearest[None], axis=2).mean(-1),
                    "own_front": (own > b).mean(0),
                }
                for method, p in controls.items():
                    # Marginal expectations add even when queries share a template.
                    value = [
                        p[same].sum(),
                        p[~same].sum(),
                        p[rejected].sum(),
                        p[new].sum(),
                    ]
                    total = totals.setdefault((rule, method), np.zeros(4))
                    total += value
        angles = np.arccos(np.concatenate([t.cosine for t in test]))
        for (rule, method), (tp, fa, added, overlap) in totals.items():
            rows.append(
                {
                    "encoder": encoder,
                    "rule": rule,
                    "method": method,
                    "denom": 10000,
                    "front_cut": cuts[rule][0],
                    "mixed_cut": cuts[rule][1],
                    "mean_degrees": np.degrees(angles).mean(),
                    "obtuse": int((angles > np.pi / 2).sum()),
                    "tp": tp,
                    "fa": fa,
                    "new_fa": added,
                    "shared_new_fa": overlap,
                }
            )
    return rows
