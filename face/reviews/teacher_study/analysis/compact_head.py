"""Standalone, per-image NumPy projection. No gallery or fitted batch statistics."""

from dataclasses import dataclass
from pathlib import Path

import numpy as np


def _as_float32(value):
    data = np.asarray(value)
    if data.dtype.kind not in "iuf":
        raise ValueError("Expected real numeric values")
    with np.errstate(over="ignore"):
        data = data.astype(np.float32, copy=False)
    if not np.isfinite(data).all():
        raise ValueError("Expected finite float32 values")
    return data


def _unit(x):
    # Rescale each vector independently to avoid overflow/underflow in its norm.
    scale = np.max(np.abs(x), axis=-1, keepdims=True)
    if not np.isfinite(scale).all() or np.any(scale == 0):
        raise ValueError("Expected finite nonzero vectors")
    scaled = x / scale
    return scaled / np.linalg.norm(scaled, axis=-1, keepdims=True)


@dataclass(frozen=True, eq=False)
class CompactHead:
    """Map (..., d) features to (..., k) unit vectors with 1 <= k <= d."""

    matrix: np.ndarray
    offset: np.ndarray

    def __post_init__(self):
        matrix = _as_float32(self.matrix).copy(order="C")
        offset = _as_float32(self.offset).copy()
        if matrix.ndim != 2 or not 1 <= matrix.shape[1] <= matrix.shape[0]:
            raise ValueError("Expected matrix shape (d, k) with 1 <= k <= d")
        if not matrix.any():
            raise ValueError("A zero matrix cannot produce unit vectors")
        if offset.shape != (matrix.shape[0],):
            raise ValueError("Expected offset shape (d,)")
        matrix.flags.writeable = offset.flags.writeable = False
        object.__setattr__(self, "matrix", matrix)
        object.__setattr__(self, "offset", offset)

    def encode(self, x) -> np.ndarray:
        """Normalize each input, subtract the offset, project, then normalize."""
        x = _as_float32(x)
        if not x.size or x.shape[-1:] != self.offset.shape:
            raise ValueError("Expected a nonempty array with final dimension d")
        with np.errstate(over="ignore", invalid="ignore"):
            projected = (_unit(x) - self.offset) @ self.matrix
        return _unit(projected)

    def save(self, path: str | Path) -> None:
        """Write exactly two numeric arrays at path, without replacing a file."""
        with Path(path).open("xb") as stream:
            np.savez(stream, matrix=self.matrix, offset=self.offset)

    @classmethod
    def load(cls, path: str | Path) -> "CompactHead":
        """Require a two-field float32 NPZ, including validated dimensions."""
        with Path(path).open("rb") as stream:
            archive = np.load(stream, allow_pickle=False)
            if not hasattr(archive, "files"):
                raise ValueError("Expected a compact head NPZ archive")
            with archive:
                if sorted(archive.files) != ["matrix", "offset"]:
                    raise ValueError("Expected exactly matrix and offset")
                matrix, offset = archive["matrix"], archive["offset"]
                for array in (matrix, offset):
                    if not isinstance(array, np.ndarray) or array.dtype != np.float32:
                        raise ValueError("Expected float32 arrays in compact head")
                return cls(matrix, offset)
