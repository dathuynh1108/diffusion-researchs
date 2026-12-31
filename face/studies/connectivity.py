"""Image-only reference walks and separately supervised matched-cosine evaluation."""

from collections import defaultdict

import numpy as np

K = 30
TEMPERATURE = 0.07
GAPS = (0.005, 0.001)
CONTROLS = (
    "cosine",
    "degree",
    "local_scaling",
    "common",
    "jaccard",
    "centroid",
    "weighted_centroid",
    "h2",
    "rewired_h3",
)


def matched(direct, labels):
    """Use each ordered positive once in Nearest. Never condition on a path score."""
    if direct.shape != (len(labels), len(labels)) or not np.isfinite(direct).all():
        raise ValueError("Expected finite endpoint similarities")
    rows = defaultdict(list)
    for anchor, scores in enumerate(direct):
        pos = np.flatnonzero(labels == labels[anchor])
        pos = pos[pos != anchor]
        neg = np.flatnonzero(labels != labels[anchor])
        if not len(pos) or not len(neg):
            raise ValueError("Need at least one positive and one negative per anchor")
        gap = scores[pos, None] - scores[None, neg]
        distance = np.abs(gap)
        # neg is in endpoint order. argmin breaks equal absolute distances by index.
        nearest = distance.argmin(axis=1)
        above = np.where(gap < 0, distance, np.inf).argmin(axis=1)
        below = np.where(gap > 0, distance, np.inf).argmin(axis=1)
        ix = np.arange(len(pos))

        def add(key, i, j, anchor=anchor, pos=pos, neg=neg):
            if len(i):
                rows[key].append(np.column_stack((np.full_like(i, anchor), pos[i], neg[j])))

        add("all", *np.nonzero(distance < GAPS[0]))
        for width, key, both in zip(
            GAPS, ("nearest", "tight"), ("bracket", "tight_bracket"), strict=True
        ):
            i = ix[distance[ix, nearest] < width]
            add(key, i, nearest[i])
            upper, lower = gap[ix, above], gap[ix, below]
            i = ix[(upper < 0) & (upper > -width) & (lower > 0) & (lower < width)]
            add(both, i, above[i])
            add(both, i, below[i])
    return {key: np.concatenate(values).T for key, values in rows.items()}


def _affinity(similarity, k):
    """Stable index order for equal neighbors. Each row chooses k references."""
    chosen = np.argsort(-similarity, axis=1, kind="stable")[:, :k]
    index = np.arange(len(chosen))[:, None], chosen
    weights = np.zeros_like(similarity)
    weights[index] = np.exp(similarity[index] / TEMPERATURE)
    return weights, similarity[index].mean(axis=1)


def edges(query, reference, k=K):
    if not 0 < k < len(reference):
        raise ValueError("Reference pool must contain more than k images")
    links, density = _affinity(query @ reference.T, k)
    similarity = reference @ reference.T
    np.fill_diagonal(similarity, -np.inf)
    graph, _ = _affinity(similarity, k)
    return links, np.maximum(graph, graph.T), density


def rewire(graph, seed):
    """Double-edge swaps on the undirected reference graph. Keep Q-R links fixed."""
    rng = np.random.default_rng(seed)
    a, b = np.nonzero(np.triu(graph, 1))
    pairs = list(zip(a.tolist(), b.tolist(), strict=True))
    new = graph.copy()
    attempts = 10 * len(pairs)
    swaps = 0
    for i, j, flip in zip(
        rng.integers(len(pairs), size=attempts).tolist(),
        rng.integers(len(pairs), size=attempts).tolist(),
        rng.integers(2, size=attempts).tolist(),
        strict=True,
    ):
        u, v = pairs[i]
        x, y = pairs[j]
        if flip:
            x, y = y, x
        if len({u, v, x, y}) < 4 or new[u, y] or new[x, v]:
            continue
        new[u, y] = new[y, u] = new[u, v]
        new[x, v] = new[v, x] = new[x, y]
        new[u, v] = new[v, u] = new[x, y] = new[y, x] = 0
        pairs[i], pairs[j] = (u, y), (x, v)
        swaps += 1
    return new, {"edges": len(pairs), "attempts": attempts, "accepted": swaps}


def kernels(links, graph):
    """Row-normalize once on [0, W; W.T, G]. Intermediate queries are forbidden."""
    degree = (graph.sum(axis=1) + links.sum(axis=0))[:, None]
    return links / links.sum(axis=1, keepdims=True), graph / degree, links.T / degree


def _centroid_cosine(weights, reference):
    avg = weights @ reference
    norm = np.linalg.norm(avg, axis=1, keepdims=True)
    if np.any(norm == 0):
        raise ValueError("Undefined centroid direction")
    unit = avg / norm
    return unit @ unit.T


def reference_scores(query, reference, seed, k=K):
    """The only input features are stored unit vectors. No label or match argument."""
    links, graph, density = edges(query, reference, k)
    qr, rr, rq = kernels(links, graph)
    mask = (links > 0).astype(np.float64)
    common = mask @ mask.T
    direct = query @ query.T
    step = qr @ rr
    shuffled, stats = rewire(graph, seed)
    _, rr_null, rq_null = kernels(links, shuffled)
    return {
        "cosine": direct,
        "degree": np.broadcast_to(links.sum(axis=1), direct.shape),
        "local_scaling": 2 * direct - (density[:, None] + density[None, :]),
        "common": common,
        "jaccard": common / (2 * k - common),
        "centroid": _centroid_cosine(mask, reference),
        "weighted_centroid": _centroid_cosine(links, reference),
        "h2": qr @ rq,
        "h3": step @ rq,
        "h4": (step @ rr) @ rq,
        "rewired_h3": (qr @ rr_null) @ rq_null,
    }, stats


def evaluate(scores, triples):
    """Counts preserve cosine ties separately from graph ties and strict flips."""
    a, p, n = triples
    gaps = {key: matrix[a, p] - matrix[a, n] for key, matrix in scores.items()}
    direct = gaps["cosine"]
    wrong, right = direct < 0, direct > 0
    rows = []
    for key, diff in gaps.items():
        if not np.isfinite(diff).all():
            raise ValueError("Non-finite ranking score")
        wins, ties = diff > 0, diff == 0
        credit = wins + 0.5 * ties
        rows.append(
            {
                "method": key,
                "triples": len(a),
                "wins": int(wins.sum()),
                "ties": int(ties.sum()),
                "accuracy": float(credit.mean()),
                "corrected": int((wins & wrong).sum()),
                "lost": int(((diff < 0) & right).sum()),
                "correction": float(credit[wrong].mean()) if wrong.any() else None,
                "preservation": float(credit[right].mean()) if right.any() else None,
            }
        )
    coverage = {
        "anchors": len(np.unique(a)),
        "positives": len(np.unique(a * len(scores["cosine"]) + p)),
        "triples": len(a),
        "direct_right": int(right.sum()),
        "direct_wrong": int(wrong.sum()),
        "direct_ties": int((direct == 0).sum()),
        "median_gap_right": float(np.median(direct[right])) if right.any() else None,
        "median_gap_wrong": float(np.median(-direct[wrong])) if wrong.any() else None,
    }
    return coverage, rows
