"""Descriptive pair-quality changes at two pooled empirical FMR budgets."""

from math import comb

import numpy as np

from . import image_verify


def _scores(x, limit):
    """Keep genuine scores in pair order and the largest negatives with pair keys."""
    n, v, _ = x.shape
    z = image_verify._panel(x, v)
    genuine = np.empty((n, comb(v, 2)))
    tail = np.empty(0)
    keys = np.empty(0, dtype=np.int64)
    for start, block, positive in image_verify._blocks(z):
        genuine[start : start + len(positive)] = positive
        # A block can contribute at most limit entries to the global tail.
        flat = block.ravel()
        size = min(limit, flat.size)
        selected = np.argpartition(flat, -size)[-size:]
        i, j = np.divmod(selected, block.shape[1])
        pair = (start * v + i) * (n * v) + start * v + j
        tail = np.concatenate((tail, flat[selected]))
        keys = np.concatenate((keys, pair))
        if len(tail) > limit:
            keep = np.argpartition(tail, -limit)[-limit:]
            tail, keys = tail[keep], keys[keep]
    # The masked lower triangle is -inf, so no masked entry can remain.
    order = np.argsort(-tail)
    return genuine.ravel(), tail[order], keys[order]


def _share(pairs, n, v, top):
    """Fraction of both-endpoint FA incidences carried by the top owners."""
    if not len(pairs):
        return float("nan")
    left, right = np.divmod(pairs, n * v)
    owners = np.concatenate((left, right)) // v
    counts = np.bincount(owners, minlength=n)
    return float(np.sort(counts)[-top:].sum() / len(owners))


def _method(x, budgets, bottom, top):
    n, v, _ = x.shape
    positive, tail, keys = _scores(x, max(budgets.values()) + 1)
    low = float(np.partition(positive, bottom - 1)[:bottom].mean())
    stats = {"true_mean": float(positive.mean()), "true_bottom20": low}
    decisions = {}
    for denom, budget in budgets.items():
        cutoff = float(tail[budget])
        hits = positive > cutoff
        false = keys[tail > cutoff]
        decisions[denom] = hits, false
        stats[f"cutoff_{denom}"] = cutoff
        stats[f"neg_top_mean_{denom}"] = (
            float(tail[:budget].mean()) if budget else float("nan")
        )
        stats[f"tp_{denom}"] = int(hits.sum())
        stats[f"fa_{denom}"] = len(false)
        stats[f"fa_top10_share_{denom}"] = _share(false, n, v, top)
    stats["gap"] = low - stats["neg_top_mean_1000"]
    return stats, decisions


def compare(raw: np.ndarray, candidate: np.ndarray) -> dict[str, int | float]:
    """Compare aligned [owner, view, feature] panels, allowing unequal widths.

    Deltas are candidate minus raw. Each method independently ranks its bottom
    ceil(20%) genuine scores and its ceil(10%) most FA-affected owners. Its
    gap subtracts the top 0.1% impostor mean from that bottom genuine mean.

    Each top mean uses exactly floor(impostors / denom) scores, including
    boundary ties. Decisions instead require a score strictly greater than
    the first excluded negative. Overlap counts identical image pairs.
    Empty tail means and zero-FA incidence shares are undefined (NaN).
    """
    raw, candidate = np.asarray(raw), np.asarray(candidate)
    if (
        raw.ndim != 3
        or candidate.ndim != 3
        or raw.shape[:2] != candidate.shape[:2]
        or raw.shape[0] < 2
        or raw.shape[1] not in (5, 8)
        or any(x.dtype.kind not in "iuf" for x in (raw, candidate))
    ):
        raise ValueError("Expected aligned real embeddings with five or eight views")
    n, v = raw.shape[:2]
    genuine, impostors = n * comb(v, 2), comb(n, 2) * v**2
    bottom, top = (genuine + 4) // 5, (n + 9) // 10
    budgets = {d: impostors // d for d in (1000, 10000)}
    before, old = _method(raw, budgets, bottom, top)
    after, new = _method(candidate, budgets, bottom, top)
    result = {
        "owners": n,
        "views": v,
        "genuine": genuine,
        "impostors": impostors,
        "bottom20_count": bottom,
        "top10_count": top,
    }
    for name, value in before.items():
        result[f"raw_{name}"] = value
        result[f"candidate_{name}"] = after[name]
        result[f"delta_{name}"] = after[name] - value
    for d, budget in budgets.items():
        old_hits, old_fa = old[d]
        new_hits, new_fa = new[d]
        overlap = np.intersect1d(old_fa, new_fa, assume_unique=True).size
        result[f"budget_{d}"] = budget
        result[f"gained_{d}"] = int((new_hits & ~old_hits).sum())
        result[f"lost_{d}"] = int((old_hits & ~new_hits).sum())
        result[f"fa_overlap_{d}"] = overlap
        result[f"fa_added_{d}"] = len(new_fa) - overlap
        result[f"fa_removed_{d}"] = len(old_fa) - overlap
    return result
