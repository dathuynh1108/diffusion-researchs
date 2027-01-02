"""Training-only pairwise angular margins from a fixed graph of class centers."""

import numpy as np
import torch
from torch.nn import functional as F

from .quality_alignment import _unit

SCALE = 64.0
BASE = 0.5
RADIUS = 0.1
TEMP = 0.05
METHODS = ("fixed", "low", "high", "direct", "two", "reverse", "shuffle", "degree")


def geometry(centers):
    """P excludes self. (P @ P)[i,j] off diagonal requires a third identity."""
    if centers.ndim != 2 or len(centers) < 3:
        raise ValueError("Expected at least three class centers")
    centers = _unit(centers)
    similarity = (centers @ centers.T).clip(-1, 1)
    kernel = np.exp(similarity / TEMP)
    np.fill_diagonal(kernel, 0)
    degree = kernel.sum(1)
    return similarity, kernel / degree[:, None], degree


def ranked(scores):
    """Midranks on the rival set only. Ties receive identical angles."""
    n = len(scores)
    if scores.shape != (n, n) or n < 3 or not np.isfinite(scores).all():
        raise ValueError("Expected finite square rival scores")
    result = np.zeros_like(scores, dtype=float)
    for i in range(n):
        rivals = np.arange(n) != i
        x = scores[i, rivals]
        ordered = np.sort(x)
        ranks = (
            np.searchsorted(ordered, x) + np.searchsorted(ordered, x, side="right") - 1
        )
        result[i, rivals] = ranks / (n - 2) - 1
    return result


def tables(centers):
    similarity, p, degree = geometry(centers)
    n = len(centers)
    direct = ranked(similarity)
    two = ranked(p @ p)
    density = ranked(np.broadcast_to(degree, (n, n)))
    mask = ~np.eye(n, dtype=bool)
    shuffle = np.zeros_like(two)
    shuffle[mask] = (
        np.random.default_rng(9101)
        .permuted(two[mask].reshape(n, n - 1), axis=1)
        .ravel()
    )
    unit = np.ones_like(two)
    variants = (np.zeros_like(two), -unit, unit, direct, two, -two, shuffle, density)
    return {
        key: (BASE + RADIUS * x).astype(np.float32)
        for key, x in zip(METHODS, variants, strict=True)
    }


def relative_logits(cosine, labels, margins):
    """A separate target angle per rival. The correct class has logit zero."""
    if (
        cosine.ndim != 2
        or labels.shape != (len(cosine),)
        or margins.shape != (cosine.shape[1], cosine.shape[1])
    ):
        raise ValueError(
            "Expected batch cosines, integer labels and a class margin matrix"
        )
    c = cosine.clamp(-1, 1)
    y = labels[:, None]
    target = c.gather(1, y)
    m = margins.detach().index_select(0, labels)
    sine = (1 - target.square()).clamp_min(torch.finfo(c.dtype).tiny).sqrt()
    cos_m, sin_m = m.cos(), m.sin()
    shifted = torch.where(
        target > -cos_m, target * cos_m - sine * sin_m, target - m * sin_m
    )
    return (SCALE * (c - shifted)).scatter(1, y, 0.0)


def loss(cosine, labels, margins):
    return F.cross_entropy(relative_logits(cosine, labels, margins), labels)


def distance_stats(walk, stationary):
    """Squared diffusion distances and diagonal contributions for a chosen time."""
    whitened = walk / np.sqrt(stationary)[None, :]
    gram = whitened @ whitened.T
    radius = np.diag(gram).copy()
    d2 = (radius[:, None] + radius[None, :] - 2 * gram).clip(min=0)
    return d2, radius


def conditional_shuffle(ranks, direct, density):
    """Reassign two-hop ranks within direct-similarity and degree strata."""
    rng = np.random.default_rng(9102)
    result = ranks.copy()
    # Finer resolution for the nearest 1% and nearest 5% of classes.
    bins = 10 * np.digitize(
        direct, [-0.8, -0.6, -0.4, -0.2, 0, 0.2, 0.4, 0.6, 0.8, 0.9, 0.98]
    )
    bins += np.digitize(density, [-0.8, -0.6, -0.4, -0.2, 0, 0.2, 0.4, 0.6, 0.8])
    for i, groups in enumerate(bins):
        order = np.argsort(groups)
        order = order[order != i]
        for indices in np.split(order, np.flatnonzero(np.diff(groups[order])) + 1):
            if len(indices) > 1:
                result[i, indices] = ranks[i, rng.permutation(indices)]
    return result


def controls(centers):
    """Follow-up controls for the reverse two-hop validation observation."""
    g, p, d = geometry(centers)
    p2 = p @ p
    pi = d / d.sum()
    density = ranked(np.broadcast_to(d, g.shape))
    direct = ranked(g)
    ranks = {
        "reverse_direct": -direct,
        "reverse_degree": -density,
        "reverse_lift": -ranked(p2 / pi[None, :]),
        "conditional": conditional_shuffle(-ranked(p2), direct, density),
    }
    for t, walk in enumerate((p, p2), start=1):
        distance, radius = distance_stats(walk, pi)
        far = ranked(distance)
        ranks[f"near{t}"] = -far
        ranks[f"far{t}"] = far
        ranks[f"radius{t}"] = ranked(np.broadcast_to(radius, g.shape))
    return {key: (BASE + RADIUS * x).astype(np.float32) for key, x in ranks.items()}
