"""Disjoint two-view templates. All image selection uses detector geometry only."""

import hashlib
from dataclasses import dataclass

import numpy as np

from . import motion_data as source
from .distance_real_data import SOURCE_SHA256
from .pose_templates import unit
from .score import read, require


def load(root=source.OUTPUT, *, replica=False):
    meta = read(root / "metadata.json")
    start = 5760 if replica else 3520
    require(
        meta["permutation_range"] == [start, start + 2000]
        and meta["reserve_range"] == [start + 2000, start + 2240]
        and meta["sampling_seed"] == 7301
        and meta["checkpoint_sha256"] == source.CHECKPOINT_SHA256
        and meta["mbf_weights_sha256"] == source.pose_data.MBF
        and meta["buffalo_sc_sha256"] == source.pose_fei.BUFFALO
        and meta["source_sha256"] == SOURCE_SHA256,
        "Wrong motion panel",
    )
    arrays = {}
    for name, size in [("geometry", 2), ("mbf", 512), ("a0", 512)]:
        x = np.load(root / (name + ".npy"), allow_pickle=False)
        require(
            x.shape == (2000, 16, size)
            and x.dtype == np.float32
            and x.flags.c_contiguous
            and np.isfinite(x).all()
            and hashlib.sha256(x).hexdigest() == meta[name + "_sha256"],
            "Unexpected cache " + name,
        )
        if size == 512:
            require(np.allclose(np.linalg.norm(x, axis=2), 1, atol=1e-5), "Wrong norms")
        arrays[name] = x.reshape(2000, 2, 8, size)
    return meta, arrays.pop("geometry").astype(float), arrays


def extremes(geometry):
    """Indices stay local to each half. Discard unsupported rows after splitting."""
    score, offset = geometry[..., 0], geometry[..., 1]
    ok = score >= source.MIN_SCORE
    lo = np.where(ok, offset, np.inf)
    hi = np.where(ok, offset, -np.inf)
    keep = (lo.min(axis=2) < hi.max(axis=2)).all(axis=1)
    return keep, np.stack((lo.argmin(2), hi.argmax(2)), axis=2)


def select(x, idx):
    return np.take_along_axis(x, idx[..., None], axis=2)


def coverage(geometry, idx, keep):
    selected = select(geometry[keep], idx[keep])
    a, b = selected[:, :, 0, 1], selected[:, :, 1, 1]
    supported = ((a <= -0.05) & (b >= 0.05)).all(axis=1)
    return {
        "total": len(keep),
        "kept": int(keep.sum()),
        "both_signs": int(((a < 0) & (b > 0)).all(axis=1).sum()),
        "both_signs_005": int(supported.sum()),
        "both_signs_02": int(((a <= -0.2) & (b >= 0.2)).all(axis=1).sum()),
        "median_span": float(np.median(b - a)),
        "median_min_conf": float(np.median(selected[..., 0].min(axis=(1, 2)))),
    }


@dataclass
class Templates:
    center: np.ndarray
    direction: np.ndarray
    endpoints: np.ndarray
    pooled: np.ndarray
    geometry: np.ndarray

    def covariates(self):
        # Two offsets, two confidences and the observable distance between endpoints.
        span = np.linalg.norm(self.endpoints[:, :, 1] - self.endpoints[:, :, 0], axis=2)
        return np.concatenate((self.geometry.reshape(*span.shape, 4), span[..., None]), axis=2)


def templates(x, geometry, idx, keep):
    z = unit(x[keep].astype(float))
    endpoints = select(z, idx[keep])
    left, right = endpoints[:, :, 0], endpoints[:, :, 1]
    return Templates(
        unit(left + right),
        unit(right - left),
        endpoints,
        unit(z.mean(2)),
        select(geometry[keep], idx[keep]),
    )


def cross(x):
    return x[:, 0] @ x[:, 1].T


def shared(fit, target, penalty=1.0):
    """Predict each direction independently using one ridge map from fit labels."""
    controls = fit.covariates().reshape(-1, 5)
    mu, scale = controls.mean(0), np.maximum(controls.std(0), 1e-6)

    def design(t):
        cov = (t.covariates() - mu) / scale
        # Keep the expected squared norms of the two input blocks comparable.
        x = np.concatenate((t.center, cov / np.sqrt(5)), axis=2)
        return x.reshape(-1, x.shape[-1])

    x = design(fit)
    y = fit.direction.reshape(len(x), -1)
    centered = x - x.mean(0)
    coef = np.linalg.solve(
        centered.T @ centered + penalty * np.eye(x.shape[1]), centered.T @ (y - y.mean(0))
    )
    return ((design(target) - x.mean(0)) @ coef + y.mean(0)).reshape(target.direction.shape)


def donors(variables):
    """Deterministic nearest disjoint pairs in standardized nuisance coordinates."""
    x = (variables - variables.mean(0)) / np.maximum(variables.std(0), 1e-6)
    require(len(x) >= 2, "Need at least two donors")
    # Pair sequentially with the nearest remaining template. For odd sizes use a final 3-cycle.
    ids = np.arange(len(x))
    perm = ids.copy()
    while len(ids) > 3:
        a, rest = ids[0], ids[1:]
        k = np.square(x[rest] - x[a]).sum(1).argmin()
        b = rest[k]
        perm[a], perm[b] = b, a
        ids = np.delete(rest, k)
    perm[ids] = np.roll(ids, 1)
    return perm


def alternate_directions(t, fit, seed):
    d = t.direction
    pred = shared(fit, t)
    rng = np.random.default_rng(seed)
    signs = rng.choice([-1, 1], size=(*d.shape[:2], 1))
    cov = t.covariates()
    # Reassign gallery B only. A common permutation on both sides would preserve matches.
    perm = donors(cov[:, 1])
    yield "signed", cross(d)
    yield "random_sign", cross(d * signs)
    yield "wrong_person", d[:, 0] @ d[perm, 1].T
    yield "shared", cross(unit(pred))
    yield "residual", cross(unit(d - pred))
    for name, feature in [
        ("absolute_pose", abs(t.geometry[..., 1])),
        ("confidence", t.geometry[..., 0]),
    ]:
        sign = np.where(feature[:, :, 1] < feature[:, :, 0], -1, 1)
        yield name, cross(d * sign[..., None])
