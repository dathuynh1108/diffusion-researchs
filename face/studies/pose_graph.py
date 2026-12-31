"""CFP roster control with the same endpoint graph for both probe poses."""

import numpy as np

from .connectivity import K
from .distance_decisions import scores
from .pose_transport import _indices

PROBES = ("front", "profile")
ROSTERS = ("FFFF", "FFPP")
METHODS = ("cosine", "centroid", "h2_sym", "sym_a0", "dd2_a0")


def matrices(z, groups):
    """Return fold-local probe-by-enrollment scores indexed by pose, roster and method.

    Each fold's row and column orders follow its input components. Only the
    reference pool changes between rosters. The scorer receives no labels.
    """
    z = np.asarray(z, dtype=np.float64)
    if (
        z.ndim != 2
        or z.shape[1] != 512
        or not np.allclose(np.linalg.norm(z, axis=1), 1, atol=1e-5, rtol=0)
    ):
        raise ValueError("Expected finite unit embeddings of shape [N, 512]")
    folds, frontal, profile = _indices(groups, len(z))
    result = []
    for fold in range(1, 11):
        f, p = frontal[folds == fold], profile[folds == fold]
        n = len(f)
        if 4 * n <= K:
            raise ValueError("Need more than 30 references per fold")
        # Both probe sets contribute to reference degrees, even when scoring one pose.
        endpoints = z[np.concatenate((f[:, 0], p[:, 0], f[:, 5]))]
        rosters = (f[:, 1:5], np.column_stack((f[:, 1:3], p[:, 1:3])))
        block = {}
        for roster, ids in zip(ROSTERS, rosters, strict=True):
            full = scores(endpoints, z[ids.ravel()], k=K)
            for i, probe in enumerate(PROBES):
                for method in METHODS:
                    block[probe, roster, method] = full[method][i * n : (i + 1) * n, 2 * n :].copy()
        result.append(block)
    return result
