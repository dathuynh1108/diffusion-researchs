"""Inductive endpoint maps on one fixed, unlabeled reference graph."""

import numpy as np
from face.studies.connectivity import K, edges
from face.studies.path_audit import basis

from .cfp import unit

SHUFFLE_SEED = 4507


def project(x: np.ndarray, refs: np.ndarray) -> dict[str, np.ndarray]:
    """Map n unit queries to their reference features, independently by row.

    The second-largest cosine is scalar. The center and top reference live in
    embedding space. Other unit vectors use one coordinate per reference.
    Comparing two diffuse rows applies the lazy step at both endpoints, so
    their cosine incorporates static H2 + 2 H3 + H4 before normalization.
    """
    q = np.asarray(x, dtype=np.float64)
    r = np.asarray(refs, dtype=np.float64)
    if q.ndim != 2 or r.ndim != 2 or q.shape[1] != r.shape[1]:
        raise ValueError("Expected two matrices with the same feature dimension")
    if len(r) < 2:
        raise ValueError("Second-neighbor support requires at least two references")
    for matrix in (q, r):
        if not np.allclose(np.linalg.norm(matrix, axis=1), 1, atol=1e-5):
            raise ValueError("Expected finite unit vectors")

    similarity = q @ r.T
    links, graph, _ = edges(q, r, k=min(K, len(r) - 1))
    entry, step = basis(links, graph, include_queries=False)
    degree = unit(entry)
    # Conjugate S only. The original entry affinities and degrees stay aligned.
    order = np.random.default_rng(SHUFFLE_SEED).permutation(len(r))
    shuffled = step[np.ix_(order, order)]
    return {
        "second": np.partition(similarity, -2, axis=1)[:, -2].copy(),
        "center": unit(links @ r),
        "overlap": unit(links),
        "degree": degree,
        "diffuse": unit((degree + degree @ step) / 2),
        "shuffled": unit((degree + degree @ shuffled) / 2),
        "top": r[np.argmax(similarity, axis=1)],
    }
