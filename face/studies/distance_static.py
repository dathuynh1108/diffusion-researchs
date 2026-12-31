"""Diffusion distance after an endpoint enters a fixed reference chain."""

import numpy as np

_ALPHAS = ((0.0, "0"), (0.5, "05"), (1.0, "1"))
STATIC_METHODS = tuple(f"ref{t}_a{tag}" for _, tag in _ALPHAS for t in (1, 2, 3))


def _negative_distance(distributions, pi):
    """Return minus squared distances with coordinate weight 1/pi."""
    z = distributions / np.sqrt(pi)
    gram = z @ z.T
    norms = gram.diagonal()
    result = (gram + gram.T) - (norms[:, None] + norms[None, :])
    # Identical distributions can give a small positive value through cancellation.
    return np.minimum(result, 0.0, out=result)


def static_scores(w, g):
    """Score endpoints against one another without adding them to the reference graph.

    W has one row per endpoint and one column per reference. G contains symmetric
    reference affinities. Hop one enters the reference set, subsequent hops stay
    there. Larger scores indicate more similar reference distributions.
    """
    w = np.asarray(w, dtype=np.float64)
    g = np.asarray(g, dtype=np.float64)
    if w.ndim != 2 or not w.size or g.shape != (w.shape[1], w.shape[1]):
        raise ValueError("Expected nonempty endpoint links and a matching reference graph")
    if not np.array_equal(g, g.T):
        raise ValueError("Expected a symmetric reference graph")
    for matrix in (w, g):
        if not np.isfinite(matrix).all() or (matrix < 0).any() or not matrix.any(axis=1).all():
            raise ValueError("Expected finite nonnegative affinities with positive row sums")

    q = g.sum(axis=1)
    result = {}
    for alpha, tag in _ALPHAS:
        scale = q ** (-alpha)
        kernel = g * np.outer(scale, scale)
        degree = kernel.sum(axis=1)
        pi = degree / degree.sum()
        chain = kernel / degree[:, None]
        # Any correction on the endpoint side cancels when normalizing its row.
        distribution = w * scale
        distribution /= distribution.sum(axis=1, keepdims=True)
        for t in (1, 2, 3):
            if t > 1:
                distribution = distribution @ chain
            result[f"ref{t}_a{tag}"] = _negative_distance(distribution, pi)
    return result
