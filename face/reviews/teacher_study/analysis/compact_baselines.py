"""Learn one encoder's projection from aligned, paired encoder outputs."""

import numpy as np


def _whitener(x: np.ndarray) -> np.ndarray:
    """Inverse square root with ridge 0.1 times the mean covariance eigenvalue."""
    cov = x.T @ x / (len(x) - 1)
    ridge = 0.1 * np.trace(cov) / len(cov)
    if ridge <= 0:
        raise ValueError("Each encoder needs positive total variance")
    values, vectors = np.linalg.eigh(cov)
    return (vectors / np.sqrt(values + ridge)) @ vectors.T


def cross_encoder(
    x: np.ndarray, y: np.ndarray
) -> dict[str, tuple[np.ndarray, np.ndarray]]:
    """Return (matrix, offset) for inference as (x - offset) @ matrix[:, :k].

    Each row is the same image in both views. PLS-SVD orders orthogonal
    directions by cross-covariance. CCA whitens both views with separate
    ridges of 0.1 times their respective mean sample covariance eigenvalues.
    Reduced-rank ridge (RRR) uses only the X ridge. It retains the singular
    values so each k-prefix preserves the inner products of the rank-k
    predictions of centered Y, omitting their orthonormal output basis.
    """
    x, y = np.asarray(x, dtype=np.float64), np.asarray(y, dtype=np.float64)
    if x.ndim != 2 or x.shape != y.shape or len(x) < 2 or x.shape[1] == 0:
        raise ValueError("Expected aligned [images, dimensions] with at least two rows")
    if not np.isfinite(x).all() or not np.isfinite(y).all():
        raise ValueError("Expected finite encoder outputs")

    offset = x.mean(axis=0)
    x = x - offset
    y = y - y.mean(axis=0)
    xy = x.T @ y / (len(x) - 1)
    wx, wy = _whitener(x), _whitener(y)
    pls, _, _ = np.linalg.svd(xy, full_matrices=False)
    whitened = wx @ xy
    cca, _, _ = np.linalg.svd(whitened @ wy, full_matrices=False)
    rrr, strength, _ = np.linalg.svd(whitened, full_matrices=False)
    return {
        "pls": (pls, offset),
        "cca": (wx @ cca, offset),
        "rrr": ((wx @ rrr) * strength, offset),
    }
