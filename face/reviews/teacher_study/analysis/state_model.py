"""Unlabeled reference verifier with an explicit outside-gallery state."""

import numpy as np
from scipy.special import expit

from . import link_teacher
from .cfp import unit
from .learn_cohort import _fit_logit
from .state_kernel import project


def gate(x, external):
    u = x.reshape(-1, x.shape[-1])
    second = np.partition(u @ external.T, -2, axis=1)[:, -2]
    return float(np.sort(second)[-(len(second) // 100) - 1])


def features(x, refs, limit):
    """x = [two roles, images per role, owners, coordinates]."""
    flat = x.reshape(-1, x.shape[-1])
    f = project(flat, refs)
    f["raw"] = flat
    use = f["second"] > limit
    f["updated"] = flat.copy()
    f["updated"][use] = unit(flat[use] + f["center"][use])
    return {k: v.reshape(*x.shape[:-1], *v.shape[1:]) for k, v in f.items()}


def affinity(a, b):
    return a[:, None] @ b[None].swapaxes(-2, -1)


def cross(f):
    p, q = f["raw"]
    a, b = f["updated"]
    return (affinity(p, b) + affinity(a, q)) / 2


def linear(x, y):
    b, w = _fit_logit(x.reshape(-1, 1), y.ravel(), 0)
    return [float(b), float(w.item())]


def fit(x, own, donor):
    n = x.shape[-2]
    half = np.arange(n) < n // 2
    cutoff = gate(x, donor.reshape(-1, donor.shape[-1]))
    batches = []
    targets = []
    for mask in [half, ~half]:
        r = np.where(mask[:, None, None], own, donor).reshape(-1, own.shape[-1])
        f = features(x, r, cutoff)
        target = (np.eye(n, dtype=bool) & mask).repeat(own.shape[1], axis=1)
        targets.append(
            (
                x.reshape(-1, x.shape[-1]),
                r,
                np.tile(target, (x.shape[0] * x.shape[1], 1)),
            )
        )
        true = np.broadcast_to(mask, f["second"].shape)
        batches.append((cross(f), f["second"], true, affinity(*f["raw"])))
    s, second, truth, raw = map(np.stack, zip(*batches, strict=True))
    same = np.broadcast_to(np.eye(n, dtype=bool), s.shape)
    return {
        "link": link_teacher.fit(targets),
        "presence": linear(second, truth),
        "cross": linear(s, same),
        "direct": linear(raw, same),
    }


def evidence(s, p, q, h):
    return s + np.log(np.maximum(2 * ((1 - p) * (1 - q) + p * q * h), 1.0e-30))


def squared_distance(outside, inside, h):
    """Squared chord distance of unit state vectors in the positive orthant."""
    return 2.0 * np.clip(1.0 - outside - inside * h, 0.0, 1.0)


def verify(x, y, refs, model):
    """Compare two single vectors using only the frozen primary verifier."""
    x, y, refs = (np.asarray(v, dtype=float) for v in (x, y, refs))
    if x.ndim != 1 or x.shape != y.shape:
        raise ValueError("Expected two vectors of the same dimension")
    f = features(np.stack([x, y])[:, None, None, :], refs, model["gate"])
    b, w = model["cross"]
    a, t = model["presence"]
    p, q = expit(a + t * f["second"].ravel())
    h = affinity(*f["diffuse"]).item()
    distance = squared_distance(np.sqrt((1 - p) * (1 - q)), np.sqrt(p * q), h)
    return float(b + w * cross(f).item() - distance)


def predict(x, refs, model):
    f = features(x, refs, model["gate"])
    raw = f["raw"]
    b, w = model["cross"]
    s = b + w * cross(f)
    a, t = model["presence"]
    prob = expit(a + t * f["second"])
    p, q = prob[0, :, None, :, None], prob[1, None, :, None, :]
    out = {
        "cosine": affinity(*raw),
        "only_f": affinity(raw[0], f["updated"][1]),
        "cross": s,
        "binary": evidence(s, p, q, 1),
    }
    similarities = {
        k: affinity(*f[k]).clip(0, 1)
        for k in ("center", "overlap", "degree", "diffuse", "shuffled")
    }
    for k, h in similarities.items():
        out[k] = evidence(s, p, q, h)
        if k in ["diffuse", "overlap"]:
            out[k + "_conflict"] = s + np.log(np.maximum(1 - p * q * (1 - h), 1.0e-30))
            out[k + "_root"] = s + 2 * np.log(
                np.maximum(np.sqrt((1 - p) * (1 - q)) + np.sqrt(p * q) * h, 1.0e-30)
            )
    # Taylor expansion at identical states. Bound the penalty at 2 logits.
    outside = np.sqrt((1 - p) * (1 - q))
    inside = np.sqrt(p * q)
    for k, h in {**similarities, "binary": 1.0}.items():
        penalty = squared_distance(outside, inside, h)
        out[k + "_bounded"] = s - penalty
        if k == "diffuse":
            out["unconditional"] = s - 2 * (1 - h)
            yes = f["second"] > model["gate"]
            a, b = yes[0, :, None, :, None], yes[1, None, :, None, :]
            out["hard"] = s - squared_distance(~a & ~b, a & b, h)
            intercept, slope = model["direct"]
            out["direct_bounded"] = intercept + slope * out["cosine"] - penalty
    link = link_teacher.predict(
        model["link"], x.reshape(-1, x.shape[-1]), refs
    ).reshape(*x.shape[:-1], -1)
    present = 1 - link[..., -1]
    u, v = present[0, :, None, :, None], present[1, None, :, None, :]
    h = affinity(*np.sqrt(link[..., :-1]))
    joint = affinity(*np.sqrt(link))
    out["link_bounded"] = s + 2 * (joint - 1)
    out["link_root"] = s + 2 * np.log(np.maximum(joint, 1.0e-30))
    out["link_conflict"] = s + np.log(
        np.maximum(1 - u * v + np.sqrt(u * v) * h, 1.0e-30)
    )
    out["link_binary"] = s + 2 * np.log(
        np.maximum(np.sqrt((1 - u) * (1 - v)) + np.sqrt(u * v), 1.0e-30)
    )
    out["link_null"] = s + np.log(
        np.maximum(2 * ((1 - u) * (1 - v) + np.sqrt(u * v) * h), 1.0e-30)
    )
    return {k: v.reshape(-1, *v.shape[-2:]) for k, v in out.items()}
