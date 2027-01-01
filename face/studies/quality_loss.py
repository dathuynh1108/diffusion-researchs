"""Full-batch hard-pair loss on the unit sphere. Use cosine alone at inference."""

from dataclasses import dataclass

import numpy as np

from . import image_verify


@dataclass(frozen=True)
class Pairs:
    left: np.ndarray
    right: np.ndarray
    value: np.ndarray

    def take(self, index):
        return Pairs(self.left[index], self.right[index], self.value[index])


def _hard_negatives(z, count):
    """Mine distinct-owner pairs globally, preserving both image indices."""
    v = z.shape[1]
    kept = None
    for start, block, _ in image_verify._blocks(z):
        flat = block.ravel()
        floor = -np.inf if kept is None or len(kept.value) < count else kept.value.min()
        indices = np.flatnonzero(flat > floor)
        if not len(indices):
            continue
        if len(indices) > count:
            indices = indices[np.argpartition(flat[indices], -count)[-count:]]
        i, j = np.divmod(indices, block.shape[1])
        items = Pairs(start * v + i, start * v + j, flat[indices])
        if kept is None:
            kept = items
        else:
            kept = Pairs(
                np.concatenate((kept.left, items.left)),
                np.concatenate((kept.right, items.right)),
                np.concatenate((kept.value, items.value)),
            )
        if len(kept.value) > count:
            kept = kept.take(np.argpartition(kept.value, -count)[-count:])
    if kept is None or len(kept.value) != count:
        raise ValueError("Insufficient negative pairs")
    return kept


def _positives(z):
    n, v, _ = z.shape
    a, b = np.triu_indices(v, 1)
    offset = v * np.arange(n)[:, None]
    return Pairs(
        (offset + a).ravel(),
        (offset + b).ravel(),
        (z @ z.swapaxes(1, 2))[:, a, b].ravel(),
    )


def mine(z, pos_fraction=0.2, neg_fraction=0.001):
    n, v, _ = z.shape
    if v < 2 or not 0 < pos_fraction <= 1 or not 0 < neg_fraction <= 1:
        raise ValueError("Expected at least two views and valid fractions")
    z = image_verify._panel(z, v)
    genuine = _positives(z)
    k = max(1, int(len(genuine.value) * pos_fraction))
    m = max(1, int(n * (n - 1) // 2 * v**2 * neg_fraction))
    return genuine.take(np.argpartition(genuine.value, k - 1)[:k]), _hard_negatives(
        z, m
    )


def derivative(z, pairs):
    """d mean cosine / d pre-normalization descriptors evaluated at unit rows."""
    flat = z.reshape(-1, z.shape[-1])
    grad = np.zeros_like(flat, dtype=float)
    for start in range(0, len(pairs.value), 4096):
        a, b, w = (
            x[start : start + 4096] for x in (pairs.left, pairs.right, pairs.value)
        )
        u, v = flat[a], flat[b]
        np.add.at(grad, a, v - u * w[:, None])
        np.add.at(grad, b, u - v * w[:, None])
    return grad / len(pairs.value)


def update(gradient, step=0.1):
    """Scale a gradient by its largest singular value before adding the residual."""
    if not 0 < step < 1:
        raise ValueError("Expected step between zero and one")
    scale = np.linalg.svd(gradient, compute_uv=False)[0]
    if not np.isfinite(scale) or scale <= 0:
        raise ValueError("Invalid gradient")
    return gradient * (step / scale)


def components(z, *, all_positive=False):
    """Return mean-score gradients for one linear map, positives first."""
    z = image_verify._panel(z, z.shape[1])
    pairs = (_positives(z),) if all_positive else mine(z)
    flat = z.reshape(-1, z.shape[-1])
    return tuple(flat.T @ derivative(z, p) for p in pairs)


def merge(head, residual):
    """Compose a post-normalization linear update, keeping the original center."""
    from ..reviews.teacher_study.analysis.compact_head import CompactHead

    width = head.matrix.shape[1]
    if residual.shape != (width, width):
        raise ValueError("Expected square update matching head width")
    return CompactHead(
        head.matrix.astype(float) @ (np.eye(width) + residual), head.offset
    )


def adapt(head, photos):
    positive, negative = components(head.encode(photos))
    return merge(head, update(positive - negative))
