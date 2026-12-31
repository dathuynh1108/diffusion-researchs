"""Three-hop reference paths and classical full-state diffusion distances."""

import numpy as np

from .connectivity import edges


def _gram(rows, pi):
    scaled = rows / np.sqrt(pi)
    return scaled @ scaled.T


def _negative_distance(gram):
    """Convert a fresh weighted Gram matrix to negative squared distances in place."""
    norms = gram.diagonal().copy()
    gram *= 2
    gram -= np.add.outer(norms, norms)
    np.minimum(gram, 0, out=gram)
    return gram


def _walk(w, g, tag):
    # Stationary probabilities must be recomputed after density correction.
    dq = w.sum(axis=1)
    dr = g.sum(axis=1) + w.sum(axis=0)
    volume = dq.sum() + dr.sum()
    pi_q, pi_r = dq / volume, dr / volume
    # P = [[0, A], [B, C]]. Propagate the query rows only.
    a = w / dq[:, None]
    b = w.T / dr[:, None]
    c = g / dr[:, None]
    dd1 = _negative_distance(_gram(a, pi_r))
    q2, r2 = a @ b, a @ c
    dd2 = _negative_distance(_gram(q2, pi_q) + _gram(r2, pi_r))
    # The query block of P^3 has exactly the paths Q -> R -> R -> Q.
    # The reference block also includes Q -> R -> Q -> R, including returns.
    h3 = r2 @ b
    r3 = q2 @ a + r2 @ c
    dd3 = _negative_distance(_gram(h3, pi_q) + _gram(r3, pi_r))
    return {
        f"h3_a{tag}": h3,
        f"sym_a{tag}": np.sqrt(h3 * h3.T),
        f"dd1_a{tag}": dd1,
        f"dd2_a{tag}": dd2,
        f"dd3_a{tag}": dd3,
    }


def full_scores(w, g) -> dict[str, np.ndarray]:
    """Score queries from Q-R links W and a symmetric loop-free R-R graph G.

    Each alpha uses the original degrees of K = [[0, W], [W.T, G]] on both
    sides. Scores are higher for closer pairs, with no endpoint masking.
    """
    w = np.asarray(w, dtype=np.float64)
    g = np.asarray(g, dtype=np.float64)
    if w.ndim != 2 or not w.size or g.shape != (w.shape[1], w.shape[1]):
        raise ValueError("Expected nonempty Q-by-R links and an R-by-R reference graph")
    if not np.array_equal(g, g.T) or g.diagonal().any():
        raise ValueError("Expected a symmetric reference graph without self-loops")
    if any(not np.isfinite(x).all() or (x < 0).any() for x in (w, g)):
        raise ValueError("Expected finite nonnegative weights")
    dq = w.sum(axis=1)
    dr = g.sum(axis=1) + w.sum(axis=0)
    if (dq <= 0).any() or (dr <= 0).any():
        raise ValueError("Every state must have positive degree")

    result = _walk(w, g, "0")
    for alpha, tag in ((0.5, "05"), (1.0, "1")):
        q, r = dq**-alpha, dr**-alpha
        result.update(_walk(w * np.outer(q, r), g * np.outer(r, r), tag))
    return result


def scores(query, reference, k=30) -> dict[str, np.ndarray]:
    """Build the shared k-neighbor graph from unit embeddings and score each pair."""
    query = np.asarray(query, dtype=np.float64)
    reference = np.asarray(reference, dtype=np.float64)
    w, g, _ = edges(query, reference, k=k)
    return full_scores(w, g)
