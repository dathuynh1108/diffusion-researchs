"""Post-hoc weighted overlap, candidate concentration, angular similarity and longer walks."""

import numpy as np

from .connectivity import edges
from .diffusion_distance import _negative_distance
from .distance_study import main
from .path_audit import unit


def components(w, g, *, late=False):
    """Use symmetric powers for the full walk. Include every query and reference."""
    w, g = np.asarray(w, dtype=np.float64), np.asarray(g, dtype=np.float64)
    n = len(w)
    k = np.block([[np.zeros((n, n)), w], [w.T, g]])
    q = k.sum(1)
    result = {}
    for alpha, tag in ((0, "0"), (0.5, "05"), (1, "1")):
        scale = q ** (-alpha)
        kernel = k * np.outer(scale, scale)
        degree = kernel.sum(1)
        pi = degree / degree.sum()
        root = np.sqrt(degree)
        symmetric = kernel / np.outer(root, root)
        # S^t / sqrt(pi_i) = P^t_ij / sqrt(pi_j) row by row.
        power = symmetric
        for t in (2, 4, 8, 16, 32, 64, 128):
            if not late and t > 16:
                break
            power = power @ power.T
            if late and t <= 16:
                continue
            z = power[:n] / np.sqrt(pi[:n, None])
            if t == 2:
                cross = z @ z.T
                result[f"cross_a{tag}"] = cross
                result[f"negative_norm_a{tag}"] = np.broadcast_to(-cross.diagonal(), cross.shape)
                result[f"angular_a{tag}"] = unit(cross)
            # Subtract the common stationary row before computing small distances.
            z -= np.sqrt(pi)
            result[f"dd{t}_a{tag}"] = _negative_distance(z @ z.T)

        # Extension onto the fixed reference chain. Start at A R, then A R^3, etc.
        scale = g.sum(1) ** (-alpha)
        w_ext = w * scale
        g_ext = g * np.outer(scale, scale)
        d = g_ext.sum(1)
        stationary = d / d.sum()
        chain = g_ext / d[:, None]
        distributions = (w_ext / w_ext.sum(1, keepdims=True)) @ chain
        for t in (4, 8, 16, 32, 64, 128):
            if not late and t > 16:
                break
            chain = chain @ chain
            distributions = distributions @ chain
            if late and t <= 16:
                continue
            z = (distributions - stationary) / np.sqrt(stationary)
            result[f"ref{t}_a{tag}"] = _negative_distance(z @ z.T)
    return result


def extended_scores(query, reference, k=30, *, late=False):
    w, g, _ = edges(query, reference, k)
    center = w @ reference
    return {
        "cosine": query @ query.T,
        "centroid": unit(center @ center.T),
        **components(w, g, late=late),
    }


if __name__ == "__main__":
    main(extended_scores, name="mechanism", pools=("covered", "half", "opposite", "external"))
