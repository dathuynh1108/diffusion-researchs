"""Select two enrollment views and test centered, piecewise linear pose responses."""

from dataclasses import dataclass

import numpy as np
import torch

from .motion_templates import donors
from .pose_templates import unit
from .score import require


def features(offset, mode="both"):
    p = np.clip(offset, -0.7, 0.7) / 0.30
    if mode == "both":
        return np.stack((p, abs(p)), axis=-1)
    require(mode in ("signed", "magnitude"), "Unknown response")
    return (p if mode == "signed" else abs(p))[..., None]


def eligible(geometry):
    a, b = geometry[:, 0], geometry[:, 1]
    ok = a[..., 0] >= 0.5
    valid = np.where(ok, a[..., 1], np.inf).min(1) < np.where(ok, a[..., 1], -np.inf).max(1)
    return valid & (b[..., 0] >= 0.5).any(1)


def enroll(geometry):
    """Use only A-side geometry. The first pair follows the original random draw."""
    score, offset = geometry[..., 0], geometry[..., 1]
    ok = score >= 0.5
    require(np.all(ok.sum(1) >= 2), "Missing enrollment shots")

    def first(key):
        return np.argsort(np.where(ok, key, np.inf), axis=1, kind="stable")[:, :2]

    def ends(key):
        order = np.argsort(np.where(ok, key, np.inf), axis=1, kind="stable")
        return np.column_stack((order[:, 0], order[np.arange(len(ok)), ok.sum(1) - 1]))

    return {
        "random": first(np.zeros_like(offset)),
        "span": ends(offset),
        "frontal": first(abs(offset)),
        "confidence": first(-score),
        "extent": ends(abs(offset)),
    }


def query(geometry, kind):
    ok = geometry[..., 0] >= 0.5
    require(np.all(ok.any(1)), "Missing probe")
    p = abs(geometry[..., 1])
    key = {"turned": -p, "front": p, "first": np.zeros_like(p)}[kind]
    return np.where(ok, key, np.inf).argmin(1)


@dataclass
class Panel:
    gallery: np.ndarray
    geometry: np.ndarray
    probe: np.ndarray
    pose: np.ndarray

    def pair(self, selection="span"):
        rows = np.arange(len(self.gallery))[:, None]
        ix = enroll(self.geometry)[selection]
        return self.gallery[rows, ix], self.geometry[rows, ix]


def prepare(x, g, kind="turned"):
    keep = eligible(g)
    ok = g[keep]
    i = query(ok[:, 1], kind)
    rows = np.flatnonzero(keep)
    return Panel(
        unit(x[rows, 0].astype(float)),
        g[rows, 0],
        unit(x[rows, 1, i].astype(float)),
        g[rows, 1, i, 1],
    )


def shared_response(panel):
    """Fixed effects for people, two shared slopes learned on the fitting split."""
    h = features(panel.geometry[..., 1])
    valid = panel.geometry[..., 0] >= 0.5
    mean = (h * valid[..., None]).sum(1) / valid.sum(1)[:, None]
    design = ((h - mean[:, None]) * valid[..., None]).reshape(-1, 2)
    x = panel.gallery.reshape(len(design), -1)
    # Centered covariates sum to zero separately within each training label.
    return np.linalg.solve(design.T @ design + 1e-8 * np.eye(2), design.T @ x)


def fit_pair(z, h, shared=None, penalty=4.0):
    """Slopes relative to a shared prior. The unpenalized intercept is at each midpoint."""
    require(
        z.shape[1] == h.shape[1] == 2 and penalty > 0, "Two views and positive shrinkage required"
    )
    dh = h[:, 1] - h[:, 0]
    dz = z[:, 1] - z[:, 0]
    if shared is not None:
        dz = dz - dh @ shared
    den = (dh**2).sum(1) + 4 * penalty
    return dh[:, :, None] * dz[:, None, :] / den[:, None, None]


def weight(z, h, probe_h, penalty=4.0):
    """Right-endpoint weights for the full probe × enrollment grid."""
    delta = h[:, 1] - h[:, 0]
    den = (delta**2).sum(1) + 4 * penalty
    return 0.5 + (probe_h @ delta.T - (h.mean(1) * delta).sum(1)) / den


def predict(center, mid, slope, target, device="cpu", block=256):
    """Cosine for q_i against c_j + (h_i − midpoint_j) B_j. Never map i to j."""
    q, h = target
    b = center - (mid[:, :, None] * slope).sum(1)
    basis = np.concatenate((b[:, None], slope), axis=1)
    coeff = np.column_stack((np.ones(len(h)), h))

    def tensor(x):
        return torch.as_tensor(x, device=device, dtype=torch.float64)

    a = tensor(basis)
    gram = (a @ a.transpose(1, 2)).flatten(1)
    result = np.empty((len(q), len(basis)))
    for start in range(0, len(q), block):
        part = slice(start, start + block)
        v = tensor(coeff[part])
        dots = tensor(q[part]) @ a.flatten(0, 1).T
        top = (dots.reshape(len(v), len(basis), -1) * v[:, None]).sum(2)
        norm2 = (v[:, :, None] * v[:, None, :]).flatten(1) @ gram.T
        result[part] = (top / norm2.sqrt()).cpu().numpy()
    require(np.isfinite(result).all(), "Degenerate predicted template")
    return result


def score_mix(z, q, w, device):
    """Independent two-weight scorer, using the exact norm of a mixed template."""
    # Keep at most one chunk of probe-by-gallery coefficients on the device.
    refs = torch.as_tensor(np.vstack([z[:, 0], z[:, 1]]), device=device)
    out = np.empty_like(w)
    similarity = (z[:, 0] * z[:, 1]).sum(1)
    for i in range(0, len(q), 256):
        s = slice(i, i + 256)
        a, b = np.split((torch.as_tensor(q[s], device=device) @ refs.T).cpu().numpy(), 2, axis=1)
        t = w[s]
        out[s] = (a * (1 - t) + b * t) / np.sqrt(1 - 2 * t * (1 - t) * (1 - similarity))
    return out


def static_scores(panel, device="cpu"):
    z, g, q = panel.gallery, panel.geometry, panel.probe

    def cosine(x):
        return (
            (torch.as_tensor(q, device=device) @ torch.as_tensor(unit(x), device=device).T)
            .cpu()
            .numpy()
        )

    rows = np.arange(len(q))[:, None]
    for key, ix in enroll(g).items():
        yield key, cosine(z[rows, ix].mean(1))
    yield "eight", cosine(z.mean(1))


def responses(panel, prior, audit, device="cpu"):
    z, g = panel.pair()
    q, p = panel.probe, panel.pose
    center = z.mean(1)
    h, t = features(g[..., 1]), features(p)
    mid = h.mean(1)
    base = np.broadcast_to(prior, (len(z), *prior.shape))
    personal = fit_pair(z, h, prior)
    direct = fit_pair(z, h)

    def score(slope, query_features=t):
        return predict(center, mid, slope, (q, query_features), device)

    yield "shared", score(base)
    yield "personal", score(base + personal)
    yield "reverse", score(base + personal, features(-p))
    perm = donors(g.reshape(len(g), -1))
    yield "donor", score(base + personal[perm])
    for mode in ("signed", "magnitude"):
        one = features(g[..., 1], mode)
        yield mode, predict(center, one.mean(1), fit_pair(z, one), (q, features(p, mode)), device)
    scores = score(direct)
    w = weight(z, h, t)
    replay = score_mix(z, q, w, device)
    audit["equivalence_error"] = float(abs(scores - replay).max())
    require(audit["equivalence_error"] < 1e-10, "Pose weighting identity failed")
    audit["outside_weight_fraction"] = float(((w < 0) | (w > 1)).mean())
    yield "local", scores
    del scores, replay
    yield "clipped", score_mix(z, q, np.clip(w, 0, 1), device)
    # Positive kernel interpolation over the identical photos. Bandwidth .30 in offset.
    offsets = g[..., 1].clip(-0.7, 0.7) / 0.30
    logit = (t[:, 0, None] - offsets.mean(1)) * (offsets[:, 1] - offsets[:, 0])
    yield "gaussian", score_mix(z, q, 1 / (1 + np.exp(-logit)), device)
