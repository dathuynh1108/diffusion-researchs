"""Static symmetric reference-walk scores and second-image cosine support.

The reference degrees exclude all endpoint links. Formulas follow
face.studies.routing_depth.scores and face.studies.routing.support.
"""

import numpy as np
from face.studies.connectivity import K, edges
from face.studies.path_audit import basis as static_basis


def scores(endpoints: np.ndarray, references: np.ndarray) -> dict[str, np.ndarray]:
    """Return three endpoint-by-endpoint scores and one support value per endpoint."""
    q = np.asarray(endpoints, dtype=np.float64)
    r = np.asarray(references, dtype=np.float64)
    if q.ndim != 2 or r.ndim != 2 or q.shape[1] != r.shape[1]:
        raise ValueError("Expected two matrices with the same feature dimension")
    if len(r) <= K:
        raise ValueError(f"Reference pool must contain more than {K} images")
    for matrix in (q, r):
        if not np.allclose(np.linalg.norm(matrix, axis=1), 1, atol=1e-5):
            raise ValueError("Expected finite unit vectors")

    similarity = q @ r.T
    second = np.partition(similarity, -2, axis=1)[:, -2].copy()
    links, graph, _ = edges(q, r, K)
    degree = links.sum(1)
    basis, step = static_basis(links, graph, False)
    scale = np.sqrt(np.outer(degree, degree))

    centers = links @ r
    gram = centers @ centers.T
    norms = np.sqrt(gram.diagonal())
    if not np.all(norms > 0):
        raise ValueError("Undefined weighted centroid direction")
    return {
        "h2": (basis @ basis.T) * scale,
        "h3": ((basis @ step) @ basis.T) * scale,
        "centroid": gram / np.outer(norms, norms),
        "second": second,
    }
