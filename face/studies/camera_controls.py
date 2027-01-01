"""Local means, reconstruction residuals and nuisance projection on fixed PCA axes."""

import numpy as np

from ..reviews.teacher_study.analysis import compact_teacher as teacher
from ..reviews.teacher_study.analysis.compact_head import CompactHead
from . import metric_head


def _knn(x: np.ndarray, k: int = 7) -> np.ndarray:
    """k other views per row, breaking exact cosine ties by image order."""
    if not 1 <= k < x.shape[1]:
        raise ValueError("Expected k between 1 and the number of peers")
    distance = -(x @ x.swapaxes(1, 2))
    index = np.arange(x.shape[1])
    distance[:, index, index] = np.inf
    nearest = np.argsort(distance, axis=-1, kind="stable")[..., :k]
    q = np.zeros_like(distance)
    np.put_along_axis(q, nearest, 1 / k, axis=-1)
    return q


def controls(x: np.ndarray, pca: CompactHead) -> dict[str, CompactHead]:
    """Fit same-width controls using the supplied PCA head's axes and offset."""
    axes = pca.matrix.astype(np.float64)
    d = len(axes)
    if (
        x.ndim != 3
        or not len(x)
        or x.shape[1:] != (32, d)
        or x.dtype.kind != "f"
        or d <= 7
    ):
        raise ValueError("Expected floating [owners, 32, PCA input dimension > 7]")

    within = np.zeros((d, d))
    scatter = {
        key: np.zeros_like(within) for key in ("knn", "residual", "soft_residual")
    }
    for start in range(0, len(x), 64):
        z = x[start : start + 64].astype(np.float64)
        norms = np.linalg.norm(z, axis=2, keepdims=True)
        if not np.allclose(norms, 1, rtol=0, atol=1e-6):
            raise ValueError("Expected unit vectors")
        z /= norms
        near = _knn(z) @ z
        p = next(v for key, v in teacher.walk_blocks(z) if key == "one")
        within += metric_head._within(z)
        scatter["knn"] += metric_head._within(near)
        # Directed neighbor weights need not preserve the owner mean.
        scatter["residual"] += metric_head._gram(z - near)
        scatter["soft_residual"] += metric_head._gram(z - p @ z)

    w = metric_head._unit_trace(within)
    heads = {}
    for name, moment in scatter.items():
        mixed = (2 * w + metric_head._unit_trace(moment)) / 3
        heads[name] = metric_head._head(axes, mixed, pca.offset)
    _, nuisance = teacher.leading(within, 7)
    heads["nap"] = CompactHead(axes - nuisance @ (nuisance.T @ axes), pca.offset)
    return heads
