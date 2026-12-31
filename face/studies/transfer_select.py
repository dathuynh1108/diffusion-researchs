"""Select matched training triples from two disjoint support draws per identity."""

import numpy as np
import torch

from .connectivity import edges, kernels, rewire
from .path_audit import basis, unit
from .topology_check import balance

LABELS = np.repeat(np.arange(16), 8)


def _margin(scores, triples):
    a, p, n = triples.T
    return scores[a, p] - scores[a, n]


def _candidates(query):
    """Return four difficult triples per identity. Break cosine ties by image index."""
    direct = query @ query.T
    same = LABELS[:, None] == LABELS[None, :]
    positive = np.where(same & ~np.eye(len(query), dtype=bool), direct, np.inf).argmin(1)
    negative = np.where(same, -np.inf, direct).argmax(1)
    triples = np.column_stack((np.arange(len(query)), positive, negative))
    margins = _margin(direct, triples).reshape(16, 8)
    keep = np.argsort(margins, axis=1, kind="stable")[:, :4]
    return triples[(keep + 8 * np.arange(16)[:, None]).ravel()]


def _scores(query, support, seed):
    links, graph, _ = edges(query, support)
    qr, rr, rq = kernels(links, graph)
    h3 = (qr @ rr) @ rq
    b, s = basis(links, graph, True)
    step = b @ s
    centroid = links @ support
    # Remove only the reference topology, preserving weighted and binary degrees.
    shuffled, swaps = rewire(graph, seed)
    strength = graph.sum(1)
    balanced, _, error = balance(shuffled, strength)
    if not np.array_equal((graph > 0).sum(1), (balanced > 0).sum(1)):
        raise RuntimeError("Reference degree changed")
    rr_null = balanced / (strength + links.sum(0))[:, None]
    # This control alone knows the candidate identities and support groupings.
    means = support.reshape(16, 8, -1).mean(1)
    norm = np.linalg.norm(means, axis=1, keepdims=True)
    if np.any(norm == 0):
        raise ValueError("Undefined prototype direction")
    return {
        "centroid": unit(centroid @ centroid.T),
        "h2": qr @ rq,
        "h3": h3,
        "h3_sym": np.sqrt(h3 * h3.T),
        "h4": unit(step @ step.T),
        "rewired": (qr @ rr_null) @ rq,
        "prototype": (query @ (means / norm).T)[:, LABELS],
    }, {"swap_rate": swaps["accepted"] / swaps["attempts"], "strength_error": error}


def _top(margins):
    ranked = np.argsort(-margins.reshape(16, 4), axis=1, kind="stable")[:, :2]
    return (ranked + np.arange(16)[:, None] * 4).ravel()


def _overlap(a, b):
    # Each candidate has a distinct anchor, so index overlap equals triple overlap.
    return float(np.isin(a, b).mean())


def selection(
    views: torch.Tensor, seed: int = 101
) -> tuple[dict[str, torch.LongTensor], dict[str, float]]:
    """Use views 0:8 as endpoints, then 8:16 and 16:24 as independent supports.

    Each teacher selects two triples per identity by its weaker signed margin
    across draws. Agreement and correctness refer to the 64 eligible triples.
    The caller is responsible for sampling distinct source images.
    """
    if views.shape != (16, 24, 512) or not views.is_floating_point():
        raise ValueError("Expected floating embeddings with shape [16, 24, 512]")
    x = views.detach().cpu().double().numpy()
    norm = np.linalg.norm(x, axis=-1, keepdims=True)
    if not np.allclose(norm, 1.0, atol=1e-3, rtol=0):
        raise ValueError("Expected finite unit embeddings")
    query, first, second = (v.reshape(128, 512) for v in np.split(x / norm, 3, axis=1))
    candidates = _candidates(query)
    uniform, seed1, seed2 = np.random.SeedSequence(seed).spawn(3)
    chosen = {
        "hard": np.arange(64).reshape(16, 4)[:, :2].ravel(),
        "uniform": _top(np.random.default_rng(uniform).random(64)),
    }
    left, l_stats = _scores(query, first, seed1)
    right, r_stats = _scores(query, second, seed2)
    stats = {
        "rewired_swap_rate": (l_stats["swap_rate"] + r_stats["swap_rate"]) / 2,
        "rewired_strength_error": max(l_stats["strength_error"], r_stats["strength_error"]),
    }
    for name, score in left.items():
        a, b = _margin(score, candidates), _margin(right[name], candidates)
        chosen[name] = _top(np.minimum(a, b))
        stats[name + "_agreement"] = float((np.sign(a) == np.sign(b)).mean())
        stats[name + "_both_correct"] = float(((a > 0) & (b > 0)).mean())
        stats[name + "_draw_overlap"] = _overlap(_top(a), _top(b))
    for name, indices in chosen.items():
        for control in ("centroid", "hard"):
            stats[f"{name}_overlap_{control}"] = _overlap(indices, chosen[control])
    return {m: torch.from_numpy(candidates[i]).long() for m, i in chosen.items()}, stats
