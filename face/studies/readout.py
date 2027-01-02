"""Adapt a single affine face readout by regularized within-owner shrinkage."""

from dataclasses import dataclass

import numpy as np

from . import channel_transfer as ct
from .quality_alignment import _unit

RIDGE = 4.0
MAP_SHARE = {"spatial": 1.0, "pool": 0.0, "mixed": 0.9, "global": 0.9, "target": 0.9}
METHODS = (*ct.PRIMARY, "affine", "output", *MAP_SHARE)


def _center(x, block):
    """Center rows in consecutive blocks, without constructing a projector."""
    parts = x.reshape(-1, block, x.shape[1])
    return (parts - parts.mean(1, keepdims=True)).reshape(x.shape)


def _scale(k, block):
    trace = np.trace(_center(k, block))
    if not trace > 0:
        raise ValueError("Kernel has no within-group variance")
    return len(k) / trace


@dataclass(frozen=True)
class Correction:
    map_scale: float
    pool_scale: float
    dual: np.ndarray

    def predict(self, space, pool):
        return (self.map_scale * space + self.pool_scale * pool) @ self.dual

    def update(self, maps):
        """Pull both linear kernels back to the original FC layout."""
        x = maps.reshape(-1, *maps.shape[-2:]).astype(float)
        if len(x) != len(self.dual):
            raise ValueError("Expected the same map order used for fitting")
        n, _c, p = x.shape
        full = x.reshape(n, -1).T @ self.dual
        pooled = x.mean(2).T @ self.dual
        return self.map_scale * full + self.pool_scale / p * pooled.repeat(p, axis=0)


def fit(space, pool, y, method, views=10, *, ridge=RIDGE):
    """Accept only square training kernels. Rows follow owner, transform, view."""
    m = len(y)
    if (
        y.ndim != 2
        or views < 2
        or m % views
        or space.shape != (m, m)
        or pool.shape != (m, m)
    ):
        raise ValueError("Expected training kernels and complete view blocks")
    if not np.isfinite(ridge) or ridge <= 0:
        raise ValueError("Ridge must be finite and positive")
    share = MAP_SHARE[method]
    a = share * _scale(space, views) if share else 0.0
    b = (1 - share) * _scale(pool, views) if share < 1 else 0.0
    # Keep scales fixed across ablations. Only the two centering operators vary.
    left = m if method in ("global", "target") else views
    right = m if method == "global" else views
    gram = _center(_center(a * space + b * pool, left).T, left)
    gram.flat[:: m + 1] += ridge
    coeff = np.linalg.solve(gram, _center(y, right))
    return Correction(a, b, _center(coeff, left))


@dataclass(frozen=True)
class Inputs:
    affine: np.ndarray
    pooled: np.ndarray
    space_gram: np.ndarray
    pool_gram: np.ndarray

    @classmethod
    def build(cls, maps, affine):
        if (
            maps.ndim != 5
            or maps.shape[:-1] != affine.shape
            or maps.shape[1:3] not in ((3, 10), (3, 4))
        ):
            raise ValueError("Expected matching maps and affine outputs")
        x = maps.reshape(-1, np.prod(maps.shape[-2:]))
        u = maps.mean(-1, dtype=float)
        flat = u.reshape(-1, u.shape[-1])
        return cls(affine, u, (x @ x.T).astype(float), flat @ flat.T)

    def block(self, train, val):
        ix = np.arange(self.affine.size // self.affine.shape[-1]).reshape(
            self.affine.shape[:-1]
        )
        if (
            np.intersect1d(train, val).size
            or min(len(train), len(val)) < 2
            or not np.array_equal(
                np.sort(np.r_[train, val]), np.unique(np.r_[train, val])
            )
            or np.min(np.r_[train, val]) < 0
            or np.max(np.r_[train, val]) >= len(ix)
        ):
            raise ValueError("Expected disjoint sets of unique owner indices")
        fit_ix = ix[train].ravel()
        rows = np.r_[fit_ix, ix[val, 0].ravel()]
        return Block(
            len(train),
            self.affine.reshape(ix.size, -1)[rows],
            self.pooled.reshape(ix.size, -1)[rows],
            self.space_gram[np.ix_(rows, fit_ix)],
            self.pool_gram[np.ix_(rows, fit_ix)],
            self.affine.shape[2],
        )


@dataclass(frozen=True)
class Block:
    owners: int
    y: np.ndarray
    u: np.ndarray
    space: np.ndarray
    pool: np.ndarray
    views: int = 10

    @property
    def fit_size(self):
        return self.owners * 3 * self.views

    def train(self, a):
        return a[: self.fit_size].reshape(self.owners, 3, self.views, -1)

    def validation(self, a):
        return a[self.fit_size :].reshape(-1, self.views, a.shape[-1])

    def adapt(self, method, *, ridge=RIDGE):
        """Return WCCN fit, validation residuals, and an optional FC update."""
        if method in ct.PRIMARY:
            z = _unit(self.y)
            model = ct.fit(self.train(z), self.train(self.u), method)
            return model, self.validation(model.residual(z, self.u)), None
        m = self.fit_size
        delta = None
        if method in MAP_SHARE:
            delta = fit(
                self.space[:m],
                self.pool[:m],
                self.y[:m],
                method,
                self.views,
                ridge=ridge,
            )
            r = self.y - delta.predict(self.space, self.pool)
        elif method == "output":
            k = self.y @ self.y[:m].T
            r = self.y - fit(
                k[:m], k[:m], self.y[:m], "spatial", self.views, ridge=ridge
            ).predict(k, k)
        elif method == "affine":
            r = self.y
        else:
            raise ValueError("Unknown head")
        model = ct.fit(self.train(r), self.train(self.u), "matched")
        return model, self.validation(r) - model.mu_z, delta
